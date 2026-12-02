// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Garry Boyer
//! Lossy timestamp rounding kernels (`Params.time_error > 0`).
//!
//! Rounds irregular blocks' timestamps onto the coarsest regular grid or clock lattice that
//! preserves every block's time-error guarantee:
//! - No tick moves by more than `time_error * TIME_ERROR_SLACK * mean_interval`.
//! - At most `1 / TIME_ERROR_OUTLIERS` (5%) of ticks in a block move by more than `time_error`
//!   times their own local interval (the smaller of the two adjacent intervals).
//!
//! For each non-regular block of at least 3 ticks, [`round_blocks`] tries in order:
//! 1. Continuing the previous block's regular lattice if both share the same clock period.
//! 2. A `1-2-5 × 10^k` grid with a phase chosen from `PHASE_STEPS` candidates, starting at the
//!    coarsest step for the block's mean interval and stepping finer (using interval pruning to
//!    skip steps that cannot satisfy the error bound).
//! 3. A custom clock lattice `origin + k * period` for clocks whose period no 1-2-5 grid divides
//!    (such as 1024 Hz or 60 Hz).
//!
//! After independent per-block rounding, [`clamp_block_boundaries`] restores cross-block
//! monotonicity wherever two adjacent blocks rounded past each other.

use crate::time::{
    detect_scan_interval, sampled_intervals, TimeEncodeError, CADENCE_SAMPLES, CADENCE_SHARE,
    INT64_MAX, INT64_MIN,
};

/// 2% slack on `time_error * mean_interval` so slight mean-interval drift across blocks does not
/// flip the chosen 1-2-5 quantum back and forth.
pub const TIME_ERROR_SLACK: f64 = 1.02;

/// Rank (0-based among positive `CADENCE_SAMPLES` intervals, ~14th percentile) jumped to when the
/// mean-interval quantum fails, skipping intermediate quanta that rarely pass on event-driven or
/// deadband-logged timestamps.
pub const SHORT_INTERVAL_RANK: usize = 2;

/// Number of candidate grid phases (multiples of `quantum / PHASE_STEPS`) evaluated per block.
pub const PHASE_STEPS: i64 = 10;

/// Number of evenly spaced ticks sampled from a block to score candidate grid phases.
pub const PHASE_SAMPLES: usize = 64;

/// Maximum quantum for phase selection; ensures `PHASE_SAMPLES` distances fit in `i64` without
/// overflow (coarser quanta stay on the epoch grid, phase 0).
pub const PHASE_QUANTUM_LIMIT: i64 = 1i64 << 56;

/// Chunk size for branch-free loops that exit early when a candidate fails.
pub const CHECK_CHUNK: usize = 64;

/// Denominator of the allowed per-tick outlier fraction (at most 1 in 20, i.e. 5%).
pub const TIME_ERROR_OUTLIERS: usize = 20;

/// Maximum tick distance from origin (and maximum step) for fast `f64` lattice rounding.
///
/// Below `2^48`, `offset / step` errs by `< 1/16` tick so adding `1/8` tick before floor matches
/// exact integer tie-up rounding.
pub const FLOAT_ROUNDING_SPAN: i64 = 1i64 << 48;

/// Chunk size for interval-based grid pruning in [`grid_cannot_meet_error`].
pub const GRID_TEST_CHUNK: usize = 64;

/// Number of intervals after which [`grid_cannot_meet_error`] stops early if forced-outlier pace
/// is too low to rule the quantum out.
pub const GRID_TEST_GIVE_UP: usize = 256;

/// Upper bound on intervals representable exactly in IEEE-754 `f64`.
pub const FLOAT_EXACT_INTERVAL: f64 = (1u64 << 52) as f64;

/// Returns the largest `{1, 2, 5} * 10^k` step not exceeding
/// `2 * time_error * TIME_ERROR_SLACK * interval`, or `1` if no step above `1` fits.
#[inline(always)]
pub fn choose_125_step(interval: f64, time_error: f64) -> i64 {
    // Rounding to step q moves each tick by at most q / 2, so q <= 2 * e * slack * interval
    // respects the max-move cap while dividing standard decimal clock periods.
    let limit = 2.0 * time_error * TIME_ERROR_SLACK * interval;
    let mut best = 1i64;
    let mut decade = 1i64;
    while (decade as f64) <= limit {
        for mantissa in [1i64, 2, 5] {
            let step = mantissa * decade;
            if (step as f64) <= limit {
                best = step;
            }
        }
        if decade > INT64_MAX / 50 {
            break;
        }
        decade *= 10;
    }
    best
}

/// Estimates a clock block's true period as a trimmed mean of its one-scan intervals.
///
/// Returns `0.0` if the block does not exhibit a regular cadence (fewer than `CADENCE_SHARE` of
/// intervals are one scan).
#[inline(always)]
pub fn estimate_clock_period(ticks: &[i64], tolerance: f64) -> f64 {
    // Require at least CADENCE_SHARE of intervals to be one scan so event streams are excluded.
    // Accumulate integer offsets from the median scan in fixed order to trim isolated glitches
    // without biasing symmetric clock jitter.
    let (scan, _, _, num_one_scan) = detect_scan_interval(ticks);
    let num_intervals = ticks.len() - 1;
    if scan == 0 || (num_one_scan as f64) < CADENCE_SHARE * (num_intervals as f64) {
        return 0.0;
    }
    let mut total = 0i64;
    let mut count = 0i64;
    for pair in ticks.windows(2) {
        let offset = pair[1].wrapping_sub(pair[0]).wrapping_sub(scan);
        let near = i64::from((offset.abs() as f64) <= tolerance);
        total = total.wrapping_add(offset.wrapping_mul(near));
        count += near;
    }
    if count != 0 {
        (scan as f64) + (total as f64) / (count as f64)
    } else {
        0.0
    }
}

/// Rounds a single tick to the nearest `phase + k * quantum` (ties up), preserving `i64` bounds.
///
/// Returns `tick` unchanged if rounding would overflow `i64`.
#[inline(always)]
fn round_tick(tick: i64, quantum: i64, phase: i64) -> i64 {
    if tick < INT64_MIN + quantum {
        return tick;
    }
    let shifted = tick - phase;
    // Euclidean remainder (matching Python `%`), so 0 <= remainder < quantum.
    let remainder = shifted.rem_euclid(quantum);
    let down = tick - remainder;
    if remainder < quantum - remainder {
        return down;
    }
    if down > INT64_MAX - quantum {
        return tick;
    }
    down + quantum
}

/// Computes `bound - base` as `f64` without signed overflow, clamped to `[-2^60, 2^60]`.
#[inline(always)]
fn float_offset(bound: i64, base: i64) -> f64 {
    let limit = (1u64 << 60) as f64;
    if bound >= base {
        (((bound as u64).wrapping_sub(base as u64)) as f64).min(limit)
    } else {
        -(((base as u64).wrapping_sub(bound as u64)) as f64).min(limit)
    }
}

/// Gathers up to `PHASE_SAMPLES` evenly spaced ticks from `times` into `out` and returns the
/// populated prefix slice.
#[inline(always)]
pub fn sample_phase_ticks<'a>(times: &[i64], out: &'a mut [i64; PHASE_SAMPLES]) -> &'a [i64] {
    let block_len = times.len();
    let num_sampled = PHASE_SAMPLES.min(block_len);
    let denom = (num_sampled - 1).max(1);
    for (sampled_idx, dst) in out[..num_sampled].iter_mut().enumerate() {
        *dst = times[sampled_idx * (block_len - 1) / denom];
    }
    &out[..num_sampled]
}

/// Selects the grid phase `0 <= phase < quantum` minimizing mean circular L1 rounding distance.
///
/// Evaluates `PHASE_STEPS` evenly spaced candidate phases (multiples of `quantum / PHASE_STEPS`)
/// with hysteresis toward `previous`'s phase (or phase `0` when `previous == INT64_MIN`) so noisy
/// clocks do not oscillate between adjacent phases across consecutive blocks.
#[inline(always)]
pub fn choose_grid_phase(
    sampled_ticks: &[i64],
    quantum: i64,
    previous: i64,
    scratch: &mut [i64; PHASE_SAMPLES],
) -> i64 {
    if quantum >= PHASE_QUANTUM_LIMIT {
        return 0;
    }
    let step = (quantum / PHASE_STEPS).max(1);
    let num_candidates = quantum / step;
    let num_sampled = sampled_ticks.len();
    let sampled = &mut scratch[..num_sampled];
    let first = sampled_ticks[0];
    let first_residue = first.rem_euclid(quantum);
    if float_offset(sampled_ticks[num_sampled - 1], first) < (FLOAT_ROUNDING_SPAN as f64)
        && quantum < FLOAT_ROUNDING_SPAN
    {
        let quantum_float = quantum as f64;
        let inverse = 1.0 / quantum_float;
        for (dst, &tick) in sampled.iter_mut().zip(sampled_ticks.iter()) {
            let offset = (tick - first + first_residue) as f64;
            let mut residue = offset - (offset * inverse).floor() * quantum_float;
            // Guard against 1-ULP boundary error near an exact multiple of quantum.
            if residue < 0.0 {
                residue += quantum_float;
            }
            if residue >= quantum_float {
                residue -= quantum_float;
            }
            *dst = residue as i64;
        }
    } else {
        for (dst, &tick) in sampled.iter_mut().zip(sampled_ticks.iter()) {
            *dst = tick.rem_euclid(quantum);
        }
    }
    // Carry forward the previous block's phase if it aligns with a candidate (epoch phase 0 if none).
    let mut previous_phase = if previous == INT64_MIN { 0 } else { -1 };
    if previous != INT64_MIN {
        let rem = previous.rem_euclid(quantum);
        if rem.rem_euclid(step) == 0 {
            previous_phase = rem;
        }
    }
    let mut best_cost = INT64_MAX;
    let mut best_phase = 0i64;
    let mut previous_cost = INT64_MAX;
    for candidate_idx in 0..num_candidates {
        let phase = candidate_idx * step;
        let mut cost = 0i64;
        for &res in sampled.iter() {
            let distance = (res - phase).abs();
            cost += distance.min(quantum - distance);
        }
        if cost < best_cost {
            best_cost = cost;
            best_phase = phase;
        }
        if phase == previous_phase {
            previous_cost = cost;
        }
    }
    if previous_cost <= best_cost + (num_sampled as i64) * step / 2 {
        return previous_phase;
    }
    best_phase
}

/// Snaps every tick in `times` to the nearest `phase + k * quantum` using exact `i64` arithmetic.
#[inline(always)]
pub fn snap_to_grid_exact(times: &[i64], quantum: i64, phase: i64, out: &mut [i64]) {
    for (&tick, dst) in times.iter().zip(out.iter_mut()) {
        *dst = round_tick(tick, quantum, phase);
    }
}

/// Snaps every tick in `times` to `origin + k * step` (`k >= min_multiple`, ties up) in `i64`.
///
/// Returns `false` (leaving `out` untouched) when `step` is outside `(0, 2^61)`.
#[inline(always)]
pub fn snap_to_lattice_exact(
    times: &[i64],
    origin: i64,
    step: i64,
    min_multiple: i64,
    out: &mut [i64],
) -> bool {
    if step <= 0 || step >= (1i64 << 61) {
        return false;
    }
    for (&tick, dst) in times.iter().zip(out.iter_mut()) {
        let offset = tick.wrapping_sub(origin);
        let mut multiple = offset.div_euclid(step);
        if 2 * (offset - multiple * step) >= step {
            multiple += 1;
        }
        *dst = origin.wrapping_add(multiple.max(min_multiple).wrapping_mul(step));
    }
    true
}

/// Estimates a clock lattice origin near `times[0]`, rounded to a clean sub-quantum step.
#[inline(always)]
pub fn estimate_lattice_origin(times: &[i64], period: i64, quantum: i64) -> i64 {
    // Average phase residuals of up to PHASE_SAMPLES ticks within a quarter period of times[0]
    // so jitter on times[0] cancels out while isolated glitches are ignored.
    let first = times[0];
    let period_float = period as f64;
    let block_len = times.len();
    let num_sampled = PHASE_SAMPLES.min(block_len);
    let denom = (num_sampled - 1).max(1);
    let mut total = 0.0;
    let mut count = 0usize;
    for sampled_idx in 0..num_sampled {
        let sample_idx = sampled_idx * (block_len - 1) / denom;
        let offset = (times[sample_idx].wrapping_sub(first)) as f64;
        let residual = offset - (offset / period_float).round_ties_even() * period_float;
        if residual.abs() < 0.25 * period_float {
            total += residual;
            count += 1;
        }
    }
    let origin = first.wrapping_add((total / (count.max(1) as f64)).round_ties_even() as i64);
    let step = (quantum / PHASE_STEPS).max(1);
    if step > 1 {
        round_tick(origin, step, 0)
    } else {
        origin
    }
}

/// Returns the next smaller `{1, 2, 5} * 10^k` step below `step` (for `step > 1`).
#[inline(always)]
fn finer_step(step: i64) -> i64 {
    let mut decade = 1i64;
    while step >= 10 * decade {
        decade *= 10;
    }
    let mantissa = step / decade;
    if mantissa == 1 {
        if decade >= 10 {
            decade / 2
        } else {
            1
        }
    } else if mantissa == 2 {
        decade
    } else {
        2 * decade
    }
}

/// Fits a custom `(origin, period)` lattice for a clock whose period no 1-2-5 grid divides.
#[inline(always)]
pub fn fit_clock_lattice(times: &[i64], interval: f64, quantum: i64, max_move: f64) -> (i64, i64) {
    // Round interval to the coarsest 1-2-5 step <= quantum whose cumulative drift over the block
    // stays within max_move / 4 (leaving the remaining budget for jitter), then fit the origin.
    let num_intervals = (times.len() - 1) as f64;
    let mut step = quantum;
    let mut period = ((interval / (step as f64)).round_ties_even().max(1.0) * (step as f64)) as i64;
    while step > 1 && (interval - (period as f64)).abs() * num_intervals > 0.25 * max_move {
        step = finer_step(step);
        period = ((interval / (step as f64)).round_ties_even().max(1.0) * (step as f64)) as i64;
    }
    (estimate_lattice_origin(times, period, quantum), period)
}

/// Checks whether every one-scan interval in `times` (within `(0.5, 1.5) * interval`) is equal.
#[inline(always)]
pub fn one_scan_intervals_equal(times: &[i64], interval: f64) -> bool {
    let lower = 0.5 * interval;
    let upper = 1.5 * interval;
    let mut scan = -1i64;
    for pair in times.windows(2) {
        let delta = pair[1].wrapping_sub(pair[0]);
        let df = delta as f64;
        if df > lower && df < upper {
            scan = delta;
            break;
        }
    }
    let mut differing_bits = 0i64;
    for pair in times.windows(2) {
        let delta = pair[1].wrapping_sub(pair[0]);
        let df = delta as f64;
        let is_scan = i64::from(df > lower && df < upper);
        differing_bits |= (delta ^ scan) * is_scan;
    }
    differing_bits == 0
}

/// Returns the common positive interval of `times` if all consecutive intervals are equal, else `0`.
#[inline(always)]
pub fn uniform_interval(times: &[i64]) -> i64 {
    let first = times[1].wrapping_sub(times[0]);
    if first <= 0 {
        return 0;
    }
    let num_intervals = times.len() - 1;
    let ticks_prev = &times[..num_intervals];
    let ticks_next = &times[1..];
    let mut differing_bits = 0i64;
    let mut chunk_start = 0;
    while chunk_start < num_intervals {
        let chunk_end = (chunk_start + CHECK_CHUNK).min(num_intervals);
        for (&next, &prev) in ticks_next[chunk_start..chunk_end]
            .iter()
            .zip(&ticks_prev[chunk_start..chunk_end])
        {
            differing_bits |= next.wrapping_sub(prev) ^ first;
        }
        if differing_bits != 0 {
            return 0;
        }
        chunk_start = chunk_end;
    }
    first
}

/// Computes each tick's local move budget: `time_error` times its smaller adjacent interval.
#[inline(always)]
pub fn compute_tick_allowances(times: &[i64], time_error: f64, out_allowed: &mut [f64]) {
    let block_len = times.len();
    out_allowed[0] = time_error * (times[1].wrapping_sub(times[0]) as f64);
    out_allowed[block_len - 1] =
        time_error * (times[block_len - 1].wrapping_sub(times[block_len - 2]) as f64);
    let num_inner = block_len - 2;
    for inner_idx in 0..num_inner {
        let own = times[inner_idx + 1]
            .wrapping_sub(times[inner_idx])
            .min(times[inner_idx + 2].wrapping_sub(times[inner_idx + 1]));
        out_allowed[inner_idx + 1] = time_error * (own as f64);
    }
}

/// Checks rounded ticks against precomputed per-tick allowances and the block-wide `max_move` cap.
///
/// Returns the largest tick displacement if the candidate passes, else `-1`.
#[inline(always)]
pub fn max_move_within_error(times: &[i64], out: &[i64], allowed: &[f64], max_move: f64) -> i64 {
    let block_len = times.len();
    let max_outliers = block_len / TIME_ERROR_OUTLIERS;
    let mut outliers = 0usize;
    let mut largest = 0i64;
    let mut too_far = 0usize;
    let mut chunk_start = 0;
    while chunk_start < block_len {
        let chunk_end = (chunk_start + CHECK_CHUNK).min(block_len);
        for ((&given, &rounded), &allow) in times[chunk_start..chunk_end]
            .iter()
            .zip(&out[chunk_start..chunk_end])
            .zip(&allowed[chunk_start..chunk_end])
        {
            let move_ticks = (rounded.wrapping_sub(given)).abs();
            let move_float = move_ticks as f64;
            too_far += usize::from(move_float > max_move);
            outliers += usize::from(move_float > allow);
            largest = largest.max(move_ticks);
        }
        if too_far != 0 || outliers > max_outliers {
            return -1;
        }
        chunk_start = chunk_end;
    }
    largest
}

/// Snaps `times` to `origin + k * step` (clamped to `[low, high]`) and checks the error bound in
/// one pass.
///
/// Returns the largest displacement (`>= 0`) on success, `-1` if the error bound is violated, or
/// `-2` if `f64` cannot guarantee exact tie-up rounding (`out` untouched; caller must use exact
/// `i64` snapping).
#[allow(clippy::too_many_arguments)]
#[inline(always)]
pub fn snap_and_check_lattice(
    times: &[i64],
    origin: i64,
    step: i64,
    min_multiple: i64,
    low: i64,
    high: i64,
    allowed: &[f64],
    max_move: f64,
    out: &mut [i64],
) -> i64 {
    let block_len = times.len();
    let first = times[0];
    let last = times[block_len - 1];
    let first_offset = float_offset(first, origin);
    let last_offset = float_offset(last, origin);
    let span_f = FLOAT_ROUNDING_SPAN as f64;
    if !(INT64_MIN + step <= first
        && last <= INT64_MAX - step
        && step < FLOAT_ROUNDING_SPAN
        && first_offset > -span_f
        && last_offset < span_f)
    {
        return -2;
    }
    let step_float = step as f64;
    let inverse = 1.0 / step_float;
    let half_up = 0.5 + 0.125 * inverse;
    let min_offset = (min_multiple as f64).max(-2.0 * span_f * inverse) * step_float;
    let low_offset = float_offset(low, origin);
    let high_offset = float_offset(high, origin);
    let floored = min_multiple != INT64_MIN;
    let clamps = low_offset > (first_offset - step_float).min(min_offset)
        || high_offset < last_offset.max(min_offset) + step_float;

    let max_outliers = block_len / TIME_ERROR_OUTLIERS;
    let mut outliers = 0usize;
    let mut largest = 0i64;
    let mut too_far = 0usize;
    let mut chunk_start = 0;
    while chunk_start < block_len {
        let chunk_end = (chunk_start + CHECK_CHUNK).min(block_len);
        for ((&given, &allow), dst) in times[chunk_start..chunk_end]
            .iter()
            .zip(&allowed[chunk_start..chunk_end])
            .zip(&mut out[chunk_start..chunk_end])
        {
            let offset = (given - origin) as f64;
            let mut rounded = (offset * inverse + half_up).floor() * step_float;
            if floored {
                rounded = rounded.max(min_offset);
            }
            if clamps {
                rounded = rounded.max(low_offset).min(high_offset);
            }
            *dst = origin + (rounded as i64);
            let move_float = (offset - rounded).abs();
            too_far += usize::from(move_float > max_move);
            outliers += usize::from(move_float > allow);
            largest = largest.max(move_float as i64);
        }
        if too_far != 0 || outliers > max_outliers {
            return -1;
        }
        chunk_start = chunk_end;
    }
    largest
}

/// Clamps a non-decreasing slice of rounded ticks in place to `[low, high]`.
#[inline(always)]
fn clamp_slice(out: &mut [i64], low: i64, high: i64) {
    let block_len = out.len();
    let mut idx = 0;
    while idx < block_len && out[idx] < low {
        out[idx] = low;
        idx += 1;
    }
    let mut idx = block_len;
    while idx > 0 && out[idx - 1] > high {
        out[idx - 1] = high;
        idx -= 1;
    }
}

/// Clamps `out` to `[low, high]` and returns [`max_move_within_error`].
#[inline(always)]
fn clamped_error(
    times: &[i64],
    out: &mut [i64],
    low: i64,
    high: i64,
    allowed: &[f64],
    max_move: f64,
) -> i64 {
    clamp_slice(out, low, high);
    max_move_within_error(times, out, allowed, max_move)
}

/// Runs [`snap_and_check_lattice`], falling back to exact `i64` snapping when `f64` is out of
/// range.
#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn snap_and_check_lattice_any(
    times: &[i64],
    origin: i64,
    step: i64,
    min_multiple: i64,
    low: i64,
    high: i64,
    allowed: &[f64],
    max_move: f64,
    out: &mut [i64],
) -> i64 {
    let largest_move = snap_and_check_lattice(
        times,
        origin,
        step,
        min_multiple,
        low,
        high,
        allowed,
        max_move,
        out,
    );
    if largest_move != -2 {
        return largest_move;
    }
    if !snap_to_lattice_exact(times, origin, step, min_multiple, out) {
        return -1;
    }
    clamped_error(times, out, low, high, allowed, max_move)
}

/// Conservative phase-independent filter that rules out a grid `quantum` from intervals alone.
///
/// Caller must pass only interior ticks far enough from block bounds and `i64` limits that
/// clamping cannot occur. Never produces a false positive.
#[inline(always)]
pub fn grid_cannot_meet_error(
    times: &[i64],
    block_len: usize,
    quantum: i64,
    time_error: f64,
) -> bool {
    let num_intervals = times.len() - 1;
    let limit = 2 * (block_len / TIME_ERROR_OUTLIERS);
    let quantum_float = quantum as f64;
    let inverse = 1.0 / quantum_float;
    // Slightly below 2 * time_error so float rounding never falsely counts a borderline interval.
    let threshold = 2.0 * time_error * (1.0 - 1e-9);
    let ticks_prev = &times[..num_intervals];
    let ticks_next = &times[1..];
    let mut forced = 0usize;
    let mut chunk_start = 0;
    while chunk_start < num_intervals {
        let chunk_end = (chunk_start + GRID_TEST_CHUNK).min(num_intervals);
        for (&next, &prev) in ticks_next[chunk_start..chunk_end]
            .iter()
            .zip(&ticks_prev[chunk_start..chunk_end])
        {
            let interval = (next.wrapping_sub(prev)) as f64;
            let mut distance =
                (interval - (interval * inverse).round_ties_even() * quantum_float).abs();
            // Handle half-way ties where round_ties_even may pick either multiple.
            distance = distance.min(quantum_float - distance);
            forced +=
                usize::from(distance > threshold * interval && interval < FLOAT_EXACT_INTERVAL);
        }
        if forced > limit {
            return true;
        }
        if chunk_end >= GRID_TEST_GIVE_UP && forced * num_intervals < limit * chunk_end {
            return false;
        }
        chunk_start = chunk_end;
    }
    false
}

/// Searches for the coarsest 1-2-5 grid step (starting from `largest_quantum`) that meets the
/// error bound.
#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn try_grid_rounding(
    times: &[i64],
    largest_quantum: i64,
    time_error: f64,
    low: i64,
    high: i64,
    previous_last: i64,
    allowed: &[f64],
    max_move: f64,
    sampled_ticks: &[i64],
    phase_scratch: &mut [i64; PHASE_SAMPLES],
    out: &mut [i64],
) -> i64 {
    let block_len = times.len();
    let (mut safe_first, mut safe_last_plus1) = (0usize, 0usize);
    if largest_quantum < (1i64 << 60) {
        let safe_low = low.max(INT64_MIN + 2 * largest_quantum) + largest_quantum;
        let safe_high = high.min(INT64_MAX - 2 * largest_quantum) - largest_quantum;
        safe_first = 0;
        let mut safe_last = block_len as isize - 1;
        while safe_first < block_len && times[safe_first] < safe_low {
            safe_first += 1;
        }
        while safe_last >= 0 && times[safe_last as usize] > safe_high {
            safe_last -= 1;
        }
        safe_last_plus1 = if safe_last >= 0 {
            (safe_last + 1) as usize
        } else {
            0
        };
    }

    let mut largest_move = -1i64;
    let mut quantum = largest_quantum;
    let mut jump = largest_quantum;
    let mut grid_failed = false;
    while largest_move < 0 && quantum > 1 {
        let pruned = grid_failed
            && safe_last_plus1 > safe_first + 1
            && grid_cannot_meet_error(
                &times[safe_first..safe_last_plus1],
                block_len,
                quantum,
                time_error,
            );
        if !pruned {
            let phase = choose_grid_phase(sampled_ticks, quantum, previous_last, phase_scratch);
            let base = round_tick(times[0], quantum, phase);
            largest_move = snap_and_check_lattice(
                times, base, quantum, INT64_MIN, low, high, allowed, max_move, out,
            );
            if largest_move == -2 {
                snap_to_grid_exact(times, quantum, phase, out);
                largest_move = clamped_error(times, out, low, high, allowed, max_move);
            }
            if largest_move < 0 && !grid_failed {
                // Mean-interval step failed: jump to the step of a short positive interval.
                let sampled = sampled_intervals(times);
                let mut positive = 0usize;
                while positive < CADENCE_SAMPLES - 1 && sampled[positive] <= 0 {
                    positive += 1;
                }
                let short = sampled[(positive + SHORT_INTERVAL_RANK).min(CADENCE_SAMPLES - 1)];
                jump = choose_125_step(short.max(1) as f64, time_error);
            }
            grid_failed = true;
        }
        quantum = finer_step(quantum).min(jump);
    }
    largest_move
}

/// Attempts to fit a custom clock lattice when grid rounding left a clock block irregular.
#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn try_clock_lattice(
    times: &[i64],
    largest_quantum: i64,
    low: i64,
    high: i64,
    allowed: &[f64],
    max_move: f64,
    trial: &mut [i64],
    out: &mut [i64],
    current_move: i64,
) -> (i64, i64) {
    let out_step = uniform_interval(out);
    if out_step != 0 {
        return (current_move, out_step);
    }
    let interval = estimate_clock_period(times, max_move);
    if interval > 0.0 && !one_scan_intervals_equal(out, interval) {
        let (origin, period) = fit_clock_lattice(times, interval, largest_quantum, max_move);
        let lattice_move = snap_and_check_lattice_any(
            times, origin, period, INT64_MIN, low, high, allowed, max_move, trial,
        );
        if lattice_move >= 0 {
            out.copy_from_slice(trial);
            return (lattice_move, uniform_interval(out));
        }
    }
    (current_move, out_step)
}

/// Rounds each irregular block's timestamps onto the first grid or lattice meeting `time_error`.
///
/// Exactly regular blocks and blocks of fewer than 3 samples are kept verbatim. Cross-block
/// ordering between independently rounded blocks is reconciled afterwards by
/// [`clamp_block_boundaries`].
///
/// `out_ticks` is populated only when at least one tick moved (i.e. `out_moves.iter().any(|&m| m > 0)`).
#[allow(clippy::too_many_arguments)]
pub fn round_blocks(
    ticks: &[i64],
    sample_offsets: &[usize],
    time_error: f64,
    lows: &[i64],
    highs: &[i64],
    seed_ticks: &[i64],
    seed_steps: &[i64],
    out_ticks: &mut [i64],
    out_moves: &mut [i64],
) -> Result<bool, TimeEncodeError> {
    let num_samples = ticks.len();
    let mut decreased = false;
    for sample_idx in 1..num_samples {
        decreased |= ticks[sample_idx] < ticks[sample_idx - 1];
    }
    if decreased {
        for sample_idx in 1..num_samples {
            if ticks[sample_idx] < ticks[sample_idx - 1] {
                return Err(TimeEncodeError::Decreasing(sample_idx));
            }
        }
    }

    let num_blocks = sample_offsets.len() - 1;
    let mut phase_scratch = [0i64; PHASE_SAMPLES];
    let mut phase_ticks = [0i64; PHASE_SAMPLES];
    let mut trial_ticks = vec![0i64; num_samples];
    let mut allowances = vec![0.0f64; num_samples];
    let mut kept = vec![false; num_blocks];
    let mut any_moved = false;
    let mut previous_last = INT64_MIN;
    let mut previous_step = 0i64;

    for block_idx in 0..num_blocks {
        let first_sample = sample_offsets[block_idx];
        let end_sample = sample_offsets[block_idx + 1];
        let block_len = end_sample - first_sample;
        out_moves[block_idx] = 0;
        if seed_ticks[block_idx] != INT64_MIN {
            previous_last = seed_ticks[block_idx];
            previous_step = seed_steps[block_idx];
        }
        if block_len == 0 {
            continue;
        }
        let times = &ticks[first_sample..end_sample];
        let step = if block_len >= 2 {
            uniform_interval(times)
        } else {
            0
        };
        let mean = if block_len >= 3 {
            (times[block_len - 1].wrapping_sub(times[0]) as f64) / ((block_len - 1) as f64)
        } else {
            0.0
        };
        // Keep exactly regular blocks and blocks of fewer than 3 samples unchanged.
        if step != 0 || mean <= 0.0 {
            kept[block_idx] = true;
            previous_last = times[block_len - 1];
            previous_step = step;
            continue;
        }

        let out = &mut out_ticks[first_sample..end_sample];
        let trial = &mut trial_ticks[first_sample..end_sample];
        let allowed = &mut allowances[first_sample..end_sample];
        compute_tick_allowances(times, time_error, allowed);
        let low = lows[block_idx];
        let high = highs[block_idx];
        let max_move = time_error * TIME_ERROR_SLACK * mean;
        let mut largest_move = -1i64;

        // Stage 1: continue the preceding regular clock if the mean interval matches its period.
        let same_clock = previous_step > 0
            && times[0] >= previous_last
            && (mean / (previous_step as f64)).round_ties_even() == 1.0;
        if same_clock {
            largest_move = snap_and_check_lattice_any(
                times,
                previous_last,
                previous_step,
                1,
                low,
                high,
                allowed,
                max_move,
                out,
            );
        }

        // Stage 2: search for the coarsest valid 1-2-5 grid step.
        let largest_quantum = choose_125_step(mean, time_error);
        if largest_move < 0 {
            let sampled_ticks = sample_phase_ticks(times, &mut phase_ticks);
            largest_move = try_grid_rounding(
                times,
                largest_quantum,
                time_error,
                low,
                high,
                previous_last,
                allowed,
                max_move,
                sampled_ticks,
                &mut phase_scratch,
                out,
            );
        }
        if largest_move < 0 {
            out.copy_from_slice(times);
            largest_move = 0;
        }

        // Stage 3: fit a custom clock lattice if a clock block remained irregular after grid
        // snapping.
        let (final_move, out_step) = try_clock_lattice(
            times,
            largest_quantum,
            low,
            high,
            allowed,
            max_move,
            trial,
            out,
            largest_move,
        );
        out_moves[block_idx] = final_move;
        any_moved |= final_move > 0;
        previous_last = out[block_len - 1];
        previous_step = out_step;
    }

    if any_moved {
        for block_idx in 0..num_blocks {
            if kept[block_idx] {
                let first_sample = sample_offsets[block_idx];
                let end_sample = sample_offsets[block_idx + 1];
                out_ticks[first_sample..end_sample]
                    .copy_from_slice(&ticks[first_sample..end_sample]);
            }
        }
    }
    Ok(any_moved)
}

/// Restores monotonic ordering across block boundaries after independent per-block rounding.
pub fn clamp_block_boundaries(
    ticks: &[i64],
    sample_offsets: &[usize],
    moves: &[i64],
    out_ticks: &mut [i64],
) {
    let num_blocks = sample_offsets.len() - 1;
    let mut previous_block: Option<usize> = None;
    let mut previous_end = 0usize;

    for block_idx in 0..num_blocks {
        let first_sample = sample_offsets[block_idx];
        let end = sample_offsets[block_idx + 1];
        if end == first_sample {
            continue;
        }
        if let Some(prev_block) = previous_block {
            if out_ticks[previous_end - 1] > out_ticks[first_sample] {
                let low = ticks[previous_end - 1];
                let high = ticks[first_sample];
                let boundary = if moves[prev_block] >= moves[block_idx] {
                    out_ticks[first_sample].max(low).min(high)
                } else {
                    out_ticks[previous_end - 1].max(low).min(high)
                };
                let mut sample_idx = previous_end;
                while sample_idx > 0 && out_ticks[sample_idx - 1] > boundary {
                    out_ticks[sample_idx - 1] = boundary;
                    sample_idx -= 1;
                }
                let mut sample_idx = first_sample;
                while sample_idx < end && out_ticks[sample_idx] < boundary {
                    out_ticks[sample_idx] = boundary;
                    sample_idx += 1;
                }
            }
        }
        previous_block = Some(block_idx);
        previous_end = end;
    }
}

/// Applies lossy `time_error` rounding to each block's timestamps and reconciles boundaries.
///
/// Returns `(rounded_ticks, max_moves)` where `rounded_ticks` is `None` when no tick moved (so
/// callers can reuse the original slice without copying) and `Some(vec)` otherwise.
#[allow(clippy::too_many_arguments)]
pub fn snap_ticks(
    ticks: &[i64],
    sample_offsets: &[usize],
    time_error: f64,
    seed_ticks: Option<&[i64]>,
    seed_steps: Option<&[i64]>,
    bounds: Option<(&[i64], &[i64])>,
) -> Result<(Option<Vec<i64>>, Vec<i64>), String> {
    let num_blocks = sample_offsets.len() - 1;
    let mut moves = vec![0i64; num_blocks];
    if time_error <= 0.0 || ticks.is_empty() {
        return Ok((None, moves));
    }
    if ticks[0] == INT64_MIN {
        return Err("times contain NaT".to_string());
    }
    let default_seed_ticks;
    let seed_ticks = match seed_ticks {
        Some(s) => s,
        None => {
            default_seed_ticks = vec![INT64_MIN; num_blocks];
            &default_seed_ticks
        }
    };
    let default_seed_steps;
    let seed_steps = match seed_steps {
        Some(s) => s,
        None => {
            default_seed_steps = vec![0i64; num_blocks];
            &default_seed_steps
        }
    };
    let default_lows;
    let default_highs;
    let (lows, highs) = match bounds {
        Some((lo, hi)) => (lo, hi),
        None => {
            default_lows = vec![INT64_MIN; num_blocks];
            default_highs = vec![INT64_MAX; num_blocks];
            (default_lows.as_slice(), default_highs.as_slice())
        }
    };

    let mut rounded = vec![0i64; ticks.len()];
    let any_moved = round_blocks(
        ticks,
        sample_offsets,
        time_error,
        lows,
        highs,
        seed_ticks,
        seed_steps,
        &mut rounded,
        &mut moves,
    )
    .map_err(|TimeEncodeError::Decreasing(idx)| decrease_error_message(ticks, idx))?;

    if !any_moved {
        return Ok((None, moves));
    }
    clamp_block_boundaries(ticks, sample_offsets, &moves, &mut rounded);
    Ok((Some(rounded), moves))
}

/// Formats the `ValueError` message matching `signewton/codec/_args.py::decrease_error`.
pub fn decrease_error_message(ticks: &[i64], sample_idx: usize) -> String {
    if ticks.contains(&INT64_MIN) {
        return "times contain NaT".to_string();
    }
    format!(
        "times must be non-decreasing: sample {sample_idx} is {}, below sample {} at {}",
        ticks[sample_idx],
        sample_idx - 1,
        ticks[sample_idx - 1]
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Rng(u64);

    impl Rng {
        fn new(seed: u64) -> Self {
            Self(seed)
        }

        fn next_u64(&mut self) -> u64 {
            self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = self.0;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^ (z >> 31)
        }

        fn range_i64(&mut self, lo: i64, hi_exclusive: i64) -> i64 {
            let span = (hi_exclusive - lo) as u64;
            lo + (self.next_u64() % span) as i64
        }

        fn range_usize(&mut self, lo: usize, hi_exclusive: usize) -> usize {
            lo + (self.next_u64() as usize) % (hi_exclusive - lo)
        }

        fn bool(&mut self, num: u64, den: u64) -> bool {
            (self.next_u64() % den) < num
        }
    }

    #[test]
    fn choose_125_step_cases() {
        const MS: f64 = 1_000_000.0;
        assert_eq!(choose_125_step(100.0, 0.05), 10);
        assert_eq!(choose_125_step(1000.0, 0.01), 20);
        assert_eq!(choose_125_step(1.0, 0.01), 1);
        assert_eq!(choose_125_step(MS, 0.05), 100_000);
        assert_eq!(choose_125_step(MS, 0.1), 200_000);
        // Slack: a slightly fast clock keeps the round step.
        assert_eq!(choose_125_step(999_990.0, 0.1), 200_000);
        assert_eq!(choose_125_step(16_666_667.0, 0.02), 500_000);
        assert_eq!(choose_125_step(MS, 0.5), 1_000_000);
        assert_eq!(choose_125_step(10.0, 0.01), 1);
        assert_eq!(choose_125_step(1e18, 0.5), 1_000_000_000_000_000_000);
    }

    #[test]
    fn round_jittery_clock_to_regular_grid() {
        // 100 Hz clock (10 ms = 10_000 us) with ±50 us jitter.
        let ticks: Vec<i64> = (0..100)
            .map(|i| 1_000_000 + i * 10_000 + ((i * 37) % 101 - 50))
            .collect();
        let offsets = [0, 100];
        let (rounded, moves) = snap_ticks(&ticks, &offsets, 0.05, None, None, None).unwrap();
        let rounded = rounded.expect("jittery ticks should snap");
        assert!(moves[0] > 0 && moves[0] <= 500);
        assert_eq!(uniform_interval(&rounded), 10_000);
    }

    #[test]
    fn fit_lattice_puts_non_decimal_clocks_on_own_period() {
        const START: i64 = 1_790_000_000_000_000_000;
        for (hz, time_error) in [(1024.0f64, 0.05), (60.0f64, 0.1)] {
            let period_f = 1e9 / hz;
            let ticks: Vec<i64> = (0..1000)
                .map(|i| START + 777_777 + ((i as f64) * period_f).round() as i64)
                .collect();
            let max_move = time_error * period_f;
            let quantum = choose_125_step(period_f, time_error);
            let (origin, period) = fit_clock_lattice(&ticks, period_f, quantum, max_move);
            let mut out = vec![0i64; ticks.len()];
            assert!(snap_to_lattice_exact(
                &ticks, origin, period, INT64_MIN, &mut out
            ));
            assert_eq!(uniform_interval(&out), period);
            let mut allowed = vec![0.0f64; ticks.len()];
            compute_tick_allowances(&ticks, time_error, &mut allowed);
            assert!(max_move_within_error(&ticks, &out, &allowed, max_move) >= 0);

            // A tick shifted further than max_move fails the check.
            let mut late = ticks.clone();
            late[500] += (2.0 * max_move) as i64;
            let (origin2, period2) = fit_clock_lattice(&late, period_f, quantum, max_move);
            assert!(snap_to_lattice_exact(
                &late, origin2, period2, INT64_MIN, &mut out
            ));
            compute_tick_allowances(&late, time_error, &mut allowed);
            assert_eq!(max_move_within_error(&late, &out, &allowed, max_move), -1);
        }
    }

    #[test]
    fn clamp_slice_and_boundaries_never_move_tick_further() {
        let mut rng = Rng::new(3);
        for _ in 0..200 {
            let len = rng.range_usize(1, 20);
            let mut ticks: Vec<i64> = (0..len).map(|_| rng.range_i64(0, 100)).collect();
            ticks.sort_unstable();
            let low = rng.range_i64(0, 50);
            let high = rng.range_i64(50, 100);
            let mut out = ticks.clone();
            clamp_slice(&mut out, low, high);
            let expected: Vec<i64> = ticks.iter().map(|&t| t.clamp(low, high)).collect();
            assert_eq!(out, expected);
        }

        for _ in 0..200 {
            let mut offsets = vec![0usize];
            for _ in 0..8 {
                let sz = rng.range_usize(1, 6);
                offsets.push(*offsets.last().unwrap() + sz);
            }
            let total = *offsets.last().unwrap();
            let mut ticks: Vec<i64> = (0..total).map(|_| rng.range_i64(0, 100)).collect();
            ticks.sort_unstable();
            let mut rounded: Vec<i64> = ticks.iter().map(|&t| t + rng.range_i64(-20, 21)).collect();
            for w in offsets.windows(2) {
                rounded[w[0]..w[1]].sort_unstable();
            }
            let moves: Vec<i64> = offsets
                .windows(2)
                .map(|w| {
                    ticks[w[0]..w[1]]
                        .iter()
                        .zip(&rounded[w[0]..w[1]])
                        .map(|(&a, &b)| (a - b).abs())
                        .max()
                        .unwrap()
                })
                .collect();
            let before: Vec<i64> = ticks
                .iter()
                .zip(&rounded)
                .map(|(&a, &b)| (a - b).abs())
                .collect();
            let mut out = rounded.clone();
            clamp_block_boundaries(&ticks, &offsets, &moves, &mut out);
            assert!(out.windows(2).all(|w| w[0] <= w[1]));
            for i in 0..total {
                assert!((out[i] - ticks[i]).abs() <= before[i]);
            }
        }
    }

    #[test]
    fn snap_and_check_lattice_matches_round_then_check() {
        const START: i64 = 1_790_000_000_000_000_000;
        let starts = [
            START,
            0,
            -INT64_MAX + 1_000_000_000,
            INT64_MAX - 1_000_000_000,
        ];
        let steps = [2i64, 5, 100, 2000, 10_000, 50_000, 976_563, 16_666_667];
        let errors = [0.01f64, 0.05, 0.2, 0.5];
        let mut rng = Rng::new(6);
        let mut checked = 0usize;

        for _ in 0..400 {
            let block_len = rng.range_usize(3, 250);
            let start = starts[rng.range_usize(0, starts.len())];
            let step = steps[rng.range_usize(0, steps.len())];
            let unit = if rng.bool(3, 10) && step % 2 == 0 {
                step / 2
            } else {
                1
            };
            let max_off = (2 * (block_len as i64) * (10_000 / unit).max(4)).max(4);
            let mut offs: Vec<i64> = (0..block_len).map(|_| rng.range_i64(0, max_off)).collect();
            offs.sort_unstable();
            let ticks: Vec<i64> = offs.iter().map(|&o| start + unit * o).collect();
            let time_error = errors[rng.range_usize(0, errors.len())];
            let low = if rng.bool(1, 2) {
                ticks[0] - rng.range_i64(0, 2 * step)
            } else {
                INT64_MIN
            };
            let high = if rng.bool(1, 2) {
                *ticks.last().unwrap() + rng.range_i64(0, 2 * step)
            } else {
                INT64_MAX
            };
            let max_move = time_error * ((*ticks.last().unwrap() - ticks[0]) as f64)
                / ((block_len - 1) as f64);

            let mut expected = vec![0i64; block_len];
            let (origin, min_multiple) = if rng.bool(1, 2) {
                let phase = rng.range_i64(0, step);
                snap_to_grid_exact(&ticks, step, phase, &mut expected);
                (round_tick(ticks[0], step, phase), INT64_MIN)
            } else {
                let origin = ticks[0] - rng.range_i64(0, 3 * step);
                assert!(snap_to_lattice_exact(
                    &ticks,
                    origin,
                    step,
                    1,
                    &mut expected
                ));
                (origin, 1)
            };
            clamp_slice(&mut expected, low, high);
            let mut allowed = vec![0.0f64; block_len];
            compute_tick_allowances(&ticks, time_error, &mut allowed);
            let expected_move = max_move_within_error(&ticks, &expected, &allowed, max_move);

            let mut out = vec![0i64; block_len];
            let got_move = snap_and_check_lattice(
                &ticks,
                origin,
                step,
                min_multiple,
                low,
                high,
                &allowed,
                max_move,
                &mut out,
            );
            if got_move == -2 {
                continue;
            }
            checked += 1;
            assert_eq!(got_move, expected_move);
            if got_move >= 0 {
                assert_eq!(out, expected);
            }
        }
        assert!(checked > 250);
    }

    #[test]
    fn grid_cannot_meet_error_has_no_false_positives() {
        const START: i64 = 1_790_000_000_000_000_000;
        let ds = [7i64, 100, 1000, 16_667, 1_000_000];
        let errors = [0.01f64, 0.05, 0.2, 0.45];
        let mut rng = Rng::new(11);
        let mut ruled_out = 0usize;

        for _ in 0..150 {
            let block_len = rng.range_usize(3, 150);
            let d = ds[rng.range_usize(0, ds.len())];
            let mut cur = START;
            let mut ticks = Vec::with_capacity(block_len);
            for _ in 0..block_len {
                cur += rng.range_i64(0, 3 * d + 1);
                ticks.push(cur);
            }
            if ticks[block_len - 1] == ticks[0] {
                continue;
            }
            let time_error = errors[rng.range_usize(0, errors.len())];
            let mean = ((ticks[block_len - 1] - ticks[0]) as f64) / ((block_len - 1) as f64);
            let max_move = time_error * TIME_ERROR_SLACK * mean;
            let mut quantum = choose_125_step(mean, time_error);
            let mut allowed = vec![0.0f64; block_len];
            compute_tick_allowances(&ticks, time_error, &mut allowed);
            let mut out = vec![0i64; block_len];
            while quantum > 1 {
                if grid_cannot_meet_error(&ticks, block_len, quantum, time_error) {
                    ruled_out += 1;
                    let step = (quantum / PHASE_STEPS).max(1);
                    let mut phase = 0i64;
                    while phase < quantum {
                        snap_to_grid_exact(&ticks, quantum, phase, &mut out);
                        assert_eq!(max_move_within_error(&ticks, &out, &allowed, max_move), -1);
                        phase += step;
                    }
                }
                quantum = finer_step(quantum);
            }
        }
        assert!(ruled_out > 20);
    }

    #[test]
    fn continuation_across_blocks_keeps_regular_clock() {
        let mut rng = Rng::new(7);
        let first: Vec<i64> = (0..500).map(|i| 1001 * i).collect();
        let second: Vec<i64> = (0..499)
            .map(|i| 1001 * (500 + i) + rng.range_i64(-20, 21))
            .collect();
        let mut both = first.clone();
        both.extend_from_slice(&second);
        let (rounded_both, _) = snap_ticks(&both, &[0, 500, 999], 0.1, None, None, None).unwrap();
        let rounded_both = rounded_both.expect("second block should snap onto 1001-tick lattice");
        let after = &rounded_both[500..];
        assert_eq!(uniform_interval(after), 1001);
        assert_eq!((after[0] - first[499]) % 1001, 0);
        for (&got, &raw) in after.iter().zip(&second) {
            assert!((got - raw).abs() <= 20);
        }

        // Passing the first block's last tick and step as seeds gives identical results.
        let (rounded_seeded, _) = snap_ticks(
            &second,
            &[0, 499],
            0.1,
            Some(&[first[499]]),
            Some(&[1001]),
            None,
        )
        .unwrap();
        assert_eq!(rounded_seeded.unwrap(), after);
    }
}
