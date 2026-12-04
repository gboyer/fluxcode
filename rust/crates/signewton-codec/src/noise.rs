// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Garry Boyer
//! White-noise level estimation and whiteness gating for quantization noise floors.
//!
//! Organized around standard digital signal processing stages:
//!
//! 1. High-pass 12th-difference estimator (`estimate_clean_noise`) with a clean-block early exit
//!    on the leading differences.
//! 2. Autocorrelation whiteness verification: lag-1 gate, lag-2 check rejecting near-Nyquist
//!    oscillations, and long-lag decay check rejecting periodic tones.
//! 3. Lower-subband anti-alias estimator (`lower_subband`, `lower_subband_masked`) for
//!    band-limited DAQs whose top band sits inside a filter stopband, plus a first-difference
//!    step cap (`first_difference_cap`).
//! 4. Dedicated paths for masked blocks containing NaNs or escaped outliers
//!    (`estimate_masked_noise`, falling back to 2nd differences when gaps are dense) and
//!    irregular timestamps (`estimate_irregular_noise`, using second divided differences on
//!    consecutive single-scan triplets when the block has a regular cadence).
//!
//! Reductions corresponding to `@njit(fastmath=True)` in `signewton/codec/_noise.py` use
//! `f64::algebraic_add` / `algebraic_sub` / `algebraic_mul` so LLVM auto-vectorizes cleanly while
//! preserving `NaN`/`Inf` safety.

use std::f64::consts::PI;
use std::sync::LazyLock;

use crate::extreme_magnitudes::{ldexp, pow2_exact, prescale, SCALE_LIMIT};
use crate::format::{CODE_NAN, CODE_ON_GRID};
use crate::time::{detect_scan_interval, CADENCE_SHARE};

/// Ratio of standard deviation to mean absolute deviation for a Gaussian distribution
/// (`sqrt(pi / 2)`).
pub const MAD_TO_SD: f64 = 1.253_314_137_315_500_3;

/// Threshold in robust standard deviations beyond which differences are clipped.
pub const CLIP_SIGMAS: f64 = 4.0;

/// Number of iterative outlier-clipping passes used when re-estimating scale.
pub const CLIP_PASSES: usize = 2;

/// High-pass difference order on regular blocks; suppresses smooth signals below `~fs/3`.
pub const NOISE_ORDER: usize = 12;

/// 12th-difference binomial coefficients `(-1)^(12 - j) * C(12, j)`, oldest sample first.
pub const NOISE_COEFS: [f64; NOISE_ORDER + 1] = [
    1.0, -12.0, 66.0, -220.0, 495.0, -792.0, 924.0, -792.0, 495.0, -220.0, 66.0, -12.0, 1.0,
];

/// Ratio of 12th-difference standard deviation to white-noise standard deviation
/// (`sqrt(C(24, 12)) = sqrt(2704156)`).
pub const SIGMA_GAIN: f64 = 1_644.431_816_768_332_7;

/// Theoretical lag-1 autocorrelation of white noise after 12th differencing (`-12 / 13`).
pub const EXPECTED_WHITE_LAG1_AUTOCORR: f64 = -(NOISE_ORDER as f64) / ((NOISE_ORDER + 1) as f64);

/// Theoretical lag-2 autocorrelation of white noise after 12th differencing
/// (`C(24, 10) / C(24, 12) = 1961256 / 2704156`).
pub const EXPECTED_WHITE_LAG2_AUTOCORR: f64 = 1_961_256.0 / 2_704_156.0;

/// Relative tolerance on lag-2 autocorrelation to reject alternating near-Nyquist tones.
pub const RHO2_TOLERANCE: f64 = 0.2;

/// Lag-1 autocorrelation gate as a fraction of white noise's theoretical lag-1 autocorrelation.
pub const NOISE_GATE: f64 = 0.9;

/// Lower-subband center frequencies (cycles/sample) tried when the top band fails the gate.
pub const SUBBAND_CENTERS: [f64; 3] = [0.375, 0.25, 0.125];

/// Length of each lower-subband bandpass FIR kernel (`13 + 5 - 1 = 17` taps).
const SUBBAND_TAPS: usize = NOISE_ORDER + 5;

/// Number of leading 12th differences inspected for the clean-block early exit.
pub const HEAD_DIFFS: usize = 128;

/// Safety multiplier on the head spread before exiting early on clean blocks.
pub const HEAD_MARGIN: f64 = 4.0;

/// Lower subbands are tried only when the top band's level exceeds `min_sigma / LOWER_BAND_REACH`.
pub const LOWER_BAND_REACH: f64 = 256.0;

/// Maximum ratio of a subband's level to the next lower subband for a flat noise plateau.
pub const PLATEAU_RATIO: f64 = 1.25;

/// Autocorrelation lags beyond every filter's support (13 and 17 taps) to reject periodic tones.
pub const DECAY_LAGS: [usize; 4] = [20, 21, 22, 23];

/// Maximum allowed `|autocorrelation|` at `DECAY_LAGS` for white noise on long blocks.
pub const DECAY_LIMIT: f64 = 0.25;

/// Short-block scaling factor (~4 standard errors) for the long-lag autocorrelation bound.
pub const DECAY_SCALE: f64 = 8.0;

/// Slack multiplier on the first-difference step cap to avoid downward bias on true white noise.
pub const CAP_RATIO: f64 = 1.25;

/// Number of evenly spread windows sampled by the first-difference step cap.
pub const CAP_WINDOWS: usize = 8;

/// First differences per window in the first-difference step cap.
pub const CAP_WINDOW_LEN: usize = 32;

/// Ratio of normalized second divided-difference standard deviation to white-noise sigma
/// (`sqrt(6)`).
pub const DIVIDED_DIFF_GAIN: f64 = 2.449_489_742_783_178;

/// Theoretical lag-1 autocorrelation of white noise after 2nd differencing (`-2 / 3`).
pub const DIVIDED_DIFF_WHITE_RHO: f64 = -2.0 / 3.0;

/// Target number of valid differences per local spread window.
pub const NOISE_WINDOW: usize = 256;

/// Minimum valid subband filter outputs required to evaluate a lower subband (`128`).
pub const MIN_SUBBAND_OUT: usize = NOISE_WINDOW / 2;

/// Flooring ratio limiting a variable-noise block to at most `1 / QUIET_RATIO` of its quietest
/// window.
pub const QUIET_RATIO: f64 = 0.75;

/// Minimum consecutive single-scan triplets required for an irregular block's noise floor.
pub const MIN_ONE_SCAN_TRIPLETS: usize = 254;

/// Builds a 17-tap bandpass FIR kernel centered at `center` cycles/sample with four extra zeros
/// at DC.
fn build_subband_kernel(center: f64) -> [f64; SUBBAND_TAPS] {
    // Modulate the 12th-difference high-pass kernel down to `center`, then convolve with
    // (1 - z^-1)^4 so low-frequency signal trends stay strongly attenuated.
    let mut modulated = [0.0f64; NOISE_ORDER + 1];
    for (j, (&coef, dst)) in NOISE_COEFS.iter().zip(modulated.iter_mut()).enumerate() {
        *dst = coef * (2.0 * PI * (0.5 - center) * (j as f64)).cos();
    }
    const DC_ZEROS: [f64; 5] = [1.0, -4.0, 6.0, -4.0, 1.0];
    let mut kernel = [0.0f64; SUBBAND_TAPS];
    for (i, &m) in modulated.iter().enumerate() {
        for (k, &d) in DC_ZEROS.iter().enumerate() {
            kernel[i + k] += m * d;
        }
    }
    kernel
}

/// Precomputed 17-tap FIR kernels and RMS white-noise gains for each lower subband.
struct SubbandTables {
    kernels: [[f64; SUBBAND_TAPS]; 3],
    gains: [f64; 3],
}

/// Lazily initialized lower-subband FIR kernels and unit white-noise RMS gains.
static SUBBAND_TABLES: LazyLock<SubbandTables> = LazyLock::new(|| {
    let mut kernels = [[0.0f64; SUBBAND_TAPS]; 3];
    let mut gains = [0.0f64; 3];
    for (band, &center) in SUBBAND_CENTERS.iter().enumerate() {
        let kernel = build_subband_kernel(center);
        let energy: f64 = kernel.iter().map(|&c| c * c).sum();
        kernels[band] = kernel;
        gains[band] = energy.sqrt();
    }
    SubbandTables { kernels, gains }
});

// ---------------------------------------------------------------------------
// Robust spread & lag-1 autocorrelation
// ---------------------------------------------------------------------------

/// Computes robust spread and lag-1 autocorrelation of contiguous differences in place.
///
/// Centers and clips `diffs` to `±CLIP_SIGMAS` of each window's robust spread so subsequent
/// whiteness checks operate on outlier-clipped differences. Returns `(0.0, 0.0)` if any window
/// has zero spread or energy.
fn robust_noise(diffs: &mut [f64], mean_diff: f64) -> (f64, f64) {
    // Partition differences into windows of at least NOISE_WINDOW samples, estimate each window's
    // robust SD via CLIP_PASSES of MAD clipping, clip the window in place, and compute lag-1
    // autocorrelation across the clipped sequence.
    let num_diffs = diffs.len();
    let num_windows = (num_diffs / NOISE_WINDOW).max(1);
    let mut smallest_spread = 0.0f64;
    let mut total_spread = 0.0f64;

    for window_idx in 0..num_windows {
        let window_start = num_diffs * window_idx / num_windows;
        let window_end = num_diffs * (window_idx + 1) / num_windows;
        let window_diffs = &mut diffs[window_start..window_end];
        let window_len = window_diffs.len();

        let mut mean_abs_dev = 0.0f64;
        for d in window_diffs.iter_mut() {
            *d = (*d).algebraic_sub(mean_diff);
            mean_abs_dev = mean_abs_dev.algebraic_add(d.abs());
        }
        mean_abs_dev /= window_len as f64;

        for _ in 0..CLIP_PASSES {
            let clip_threshold = CLIP_SIGMAS * MAD_TO_SD * mean_abs_dev;
            let mut clipped_sum = 0.0f64;
            let mut kept_count = 0i64;
            for &d in window_diffs.iter() {
                let abs_diff = d.abs();
                let is_within = abs_diff <= clip_threshold;
                clipped_sum = clipped_sum.algebraic_add(if is_within { abs_diff } else { 0.0 });
                kept_count += i64::from(is_within);
            }
            mean_abs_dev = if kept_count > 0 {
                clipped_sum / (kept_count as f64)
            } else {
                0.0
            };
        }

        let spread = MAD_TO_SD * mean_abs_dev;
        if !(spread > 0.0) {
            return (0.0, 0.0);
        }
        smallest_spread = if window_idx == 0 {
            spread
        } else {
            smallest_spread.min(spread)
        };
        total_spread += spread;

        let clip_threshold = CLIP_SIGMAS * spread;
        for d in window_diffs.iter_mut() {
            *d = (*d).max(-clip_threshold).min(clip_threshold);
        }
    }

    // Accumulate lag-1 cross-product and total energy over clipped differences.
    let mut sum_sq_diffs = diffs[0].algebraic_mul(diffs[0]);
    let mut lag1_cross_prod = 0.0f64;
    for (&curr, &prev) in diffs[1..].iter().zip(diffs[..num_diffs - 1].iter()) {
        sum_sq_diffs = sum_sq_diffs.algebraic_add(curr.algebraic_mul(curr));
        lag1_cross_prod = lag1_cross_prod.algebraic_add(curr.algebraic_mul(prev));
    }
    if !(sum_sq_diffs > 0.0) {
        return (0.0, 0.0);
    }
    let rho = (lag1_cross_prod / ((num_diffs - 1) as f64)) / (sum_sq_diffs / (num_diffs as f64));
    (
        (total_spread / (num_windows as f64)).min(smallest_spread / QUIET_RATIO),
        rho,
    )
}

/// Computes robust spread and lag-1 autocorrelation on masked differences in place.
///
/// `weights` is `1.0` for valid entries and `0.0` for invalid entries; `num_valid` is its sum
/// (must be `> 0`). Returns `(0.0, 0.0)` if any window has zero spread or no valid pairs.
fn robust_noise_weighted(
    diffs: &mut [f64],
    weights: &[f64],
    num_valid: f64,
    mean_diff: f64,
) -> (f64, f64) {
    // Partition by equal valid-sample counts rather than raw index counts so gaps do not create
    // sparse windows, then run the same iterative MAD clipping and lag-1 autocorrelation as
    // `robust_noise` over masked entries and adjacent valid pairs.
    let num_diffs = diffs.len();
    let num_windows = ((num_valid as usize) / NOISE_WINDOW).max(1);
    let mut smallest_spread = 0.0f64;
    let mut total_spread = 0.0f64;
    let mut window_start = 0usize;
    let mut valid_seen = 0.0f64;

    for window_idx in 0..num_windows {
        let mut window_end = num_diffs;
        if window_idx < num_windows - 1 {
            let target = (num_valid * ((window_idx + 1) as f64) / (num_windows as f64)).floor();
            window_end = window_start;
            // Advance by at least the remaining valid-count shortfall (each entry contributes <= 1).
            while valid_seen < target {
                let shortfall = (target - valid_seen) as usize;
                let mut chunk_valid = 0.0f64;
                for &w in &weights[window_end..window_end + shortfall] {
                    chunk_valid = chunk_valid.algebraic_add(w);
                }
                valid_seen += chunk_valid;
                window_end += shortfall;
            }
        }

        let window_diffs = &mut diffs[window_start..window_end];
        let window_weights = &weights[window_start..window_end];
        let mut window_valid = 0.0f64;
        let mut mean_abs_dev = 0.0f64;
        for (d, &w) in window_diffs.iter_mut().zip(window_weights.iter()) {
            *d = (*d).algebraic_sub(mean_diff).algebraic_mul(w);
            window_valid = window_valid.algebraic_add(w);
            mean_abs_dev = mean_abs_dev.algebraic_add(d.abs());
        }
        mean_abs_dev /= window_valid;

        for _ in 0..CLIP_PASSES {
            let clip_threshold = CLIP_SIGMAS * MAD_TO_SD * mean_abs_dev;
            let mut clipped_sum = 0.0f64;
            let mut kept_count = 0.0f64;
            for (&d, &w) in window_diffs.iter().zip(window_weights.iter()) {
                let abs_diff = d.abs();
                let is_kept = if abs_diff <= clip_threshold { w } else { 0.0 };
                clipped_sum = clipped_sum.algebraic_add(abs_diff.algebraic_mul(is_kept));
                kept_count = kept_count.algebraic_add(is_kept);
            }
            mean_abs_dev = if kept_count > 0.0 {
                clipped_sum / kept_count
            } else {
                0.0
            };
        }

        let spread = MAD_TO_SD * mean_abs_dev;
        if !(spread > 0.0) {
            return (0.0, 0.0);
        }
        smallest_spread = if window_idx == 0 {
            spread
        } else {
            smallest_spread.min(spread)
        };
        total_spread += spread;

        let clip_threshold = CLIP_SIGMAS * spread;
        for d in window_diffs.iter_mut() {
            *d = (*d).max(-clip_threshold).min(clip_threshold);
        }
        window_start = window_end;
    }

    // Accumulate lag-1 cross-product only over adjacent pairs where both entries are valid.
    let mut sum_sq_diffs = diffs[0].algebraic_mul(diffs[0]);
    let mut lag1_cross_prod = 0.0f64;
    let mut valid_pairs = 0.0f64;
    for (((&d_curr, &d_prev), &w_curr), &w_prev) in diffs[1..]
        .iter()
        .zip(diffs[..num_diffs - 1].iter())
        .zip(weights[1..].iter())
        .zip(weights[..num_diffs - 1].iter())
    {
        sum_sq_diffs = sum_sq_diffs.algebraic_add(d_curr.algebraic_mul(d_curr));
        lag1_cross_prod = lag1_cross_prod.algebraic_add(d_curr.algebraic_mul(d_prev));
        valid_pairs = valid_pairs.algebraic_add(w_curr.algebraic_mul(w_prev));
    }
    if !(sum_sq_diffs > 0.0) || valid_pairs == 0.0 {
        return (0.0, 0.0);
    }
    let rho = (lag1_cross_prod / valid_pairs) / (sum_sq_diffs / num_valid);
    (
        (total_spread / (num_windows as f64)).min(smallest_spread / QUIET_RATIO),
        rho,
    )
}

/// Converts raw difference statistics into signal-unit `sigma` and normalized `rho_share`.
fn weighted_spread(
    diffs: &mut [f64],
    weights: &[f64],
    num_valid: f64,
    sum_diffs: f64,
    scale_exp: i32,
    gain: f64,
    white_rho: f64,
) -> (f64, f64) {
    let (spread, rho) = if num_valid == (diffs.len() as f64) {
        robust_noise(diffs, sum_diffs / num_valid)
    } else {
        robust_noise_weighted(diffs, weights, num_valid, sum_diffs / num_valid)
    };
    (ldexp(spread / gain, scale_exp), rho / white_rho)
}

// ---------------------------------------------------------------------------
// Whiteness checks (lag-2 & long-lag decay)
// ---------------------------------------------------------------------------

/// Checks whether autocorrelations at `DECAY_LAGS` stay below the white-noise decay bound.
fn autocorr_decays_at_long_lags(clipped: &[f64]) -> bool {
    // Lags 20..23 lie strictly outside the 13- and 17-tap kernel supports, so white noise is
    // uncorrelated there while periodic tones retain large autocorrelation.
    let num_diffs = clipped.len();
    let longest = DECAY_LAGS[DECAY_LAGS.len() - 1];
    if num_diffs <= 2 * longest {
        return false;
    }
    let mut sum_sq = 0.0f64;
    for &val in clipped {
        sum_sq = sum_sq.algebraic_add(val.algebraic_mul(val));
    }
    if !(sum_sq > 0.0) {
        return false;
    }
    let limit = DECAY_LIMIT.max(DECAY_SCALE / (num_diffs as f64).sqrt());
    for &lag in &DECAY_LAGS {
        let mut cross = 0.0f64;
        for (&later, &earlier) in clipped[lag..].iter().zip(clipped[..num_diffs - lag].iter()) {
            cross = cross.algebraic_add(later.algebraic_mul(earlier));
        }
        if (cross / sum_sq).abs() >= limit {
            return false;
        }
    }
    true
}

/// Verifies lag-2 whiteness and long-lag autocorrelation decay on clean clipped differences.
fn passes_lag2_and_long_lag_whiteness(clipped: &[f64]) -> bool {
    // Fuse energy, lag-2, and all four long-lag cross-products into a single pass over offset
    // slices so LLVM vectorizes all six reductions together.
    let num_diffs = clipped.len();
    let first = DECAY_LAGS[DECAY_LAGS.len() - 1];
    if num_diffs <= 2 * first {
        return false;
    }
    let count = num_diffs - first;
    let base = &clipped[first..];
    let lag2s = &clipped[first - 2..num_diffs - 2];
    let lag_a = &clipped[first - DECAY_LAGS[0]..num_diffs - DECAY_LAGS[0]];
    let lag_b = &clipped[first - DECAY_LAGS[1]..num_diffs - DECAY_LAGS[1]];
    let lag_c = &clipped[first - DECAY_LAGS[2]..num_diffs - DECAY_LAGS[2]];
    let lag_d = &clipped[..count];

    let (mut sum_sq, mut cross2, mut cross_a, mut cross_b, mut cross_c, mut cross_d) =
        (0.0f64, 0.0f64, 0.0f64, 0.0f64, 0.0f64, 0.0f64);
    for idx in 0..count {
        let value = base[idx];
        sum_sq = sum_sq.algebraic_add(value.algebraic_mul(value));
        cross2 = cross2.algebraic_add(value.algebraic_mul(lag2s[idx]));
        cross_a = cross_a.algebraic_add(value.algebraic_mul(lag_a[idx]));
        cross_b = cross_b.algebraic_add(value.algebraic_mul(lag_b[idx]));
        cross_c = cross_c.algebraic_add(value.algebraic_mul(lag_c[idx]));
        cross_d = cross_d.algebraic_add(value.algebraic_mul(lag_d[idx]));
    }
    if !(sum_sq > 0.0) {
        return false;
    }
    if !(((cross2 / sum_sq) / EXPECTED_WHITE_LAG2_AUTOCORR - 1.0).abs() < RHO2_TOLERANCE) {
        return false;
    }
    let limit = DECAY_LIMIT.max(DECAY_SCALE / (num_diffs as f64).sqrt());
    let longest = cross_a
        .abs()
        .max(cross_b.abs())
        .max(cross_c.abs().max(cross_d.abs()));
    longest < limit * sum_sq
}

/// Checks long-lag autocorrelation decay over valid pairs of masked clipped differences.
fn masked_autocorr_decays_at_long_lags(clipped: &[f64], weights: &[f64], num_valid: f64) -> bool {
    let num_diffs = clipped.len();
    let longest = DECAY_LAGS[DECAY_LAGS.len() - 1];
    if num_diffs <= 2 * longest || num_valid <= (2 * longest) as f64 {
        return false;
    }
    let limit = DECAY_LIMIT.max(DECAY_SCALE / num_valid.sqrt());
    for &lag in &DECAY_LAGS {
        let mut sum_sq = 0.0f64;
        let mut cross = 0.0f64;
        for diff_idx in lag..num_diffs {
            let pair = weights[diff_idx].algebraic_mul(weights[diff_idx - lag]);
            let val = clipped[diff_idx];
            sum_sq = sum_sq.algebraic_add(val.algebraic_mul(val).algebraic_mul(pair));
            cross = cross.algebraic_add(
                val.algebraic_mul(clipped[diff_idx - lag])
                    .algebraic_mul(pair),
            );
        }
        if !(sum_sq > 0.0) || (cross / sum_sq).abs() >= limit {
            return false;
        }
    }
    true
}

/// Verifies lag-2 whiteness and long-lag decay over valid pairs of masked clipped differences.
fn passes_masked_whiteness(clipped: &[f64], weights: &[f64], num_valid: f64) -> bool {
    let num_diffs = clipped.len();
    let mut sum_sq = 0.0f64;
    let mut lag2 = 0.0f64;
    for diff_idx in 2..num_diffs {
        let pair = weights[diff_idx].algebraic_mul(weights[diff_idx - 2]);
        let val = clipped[diff_idx];
        sum_sq = sum_sq.algebraic_add(val.algebraic_mul(val).algebraic_mul(pair));
        lag2 = lag2.algebraic_add(val.algebraic_mul(clipped[diff_idx - 2]).algebraic_mul(pair));
    }
    if !(sum_sq > 0.0) {
        return false;
    }
    if !(((lag2 / sum_sq) / EXPECTED_WHITE_LAG2_AUTOCORR - 1.0).abs() < RHO2_TOLERANCE) {
        return false;
    }
    masked_autocorr_decays_at_long_lags(clipped, weights, num_valid)
}

// ---------------------------------------------------------------------------
// Lower-subband (anti-alias) estimator & first-difference step cap
// ---------------------------------------------------------------------------

/// Computes a lower subband's noise level (in scaled units) and long-lag decay status on clean
/// samples.
fn subband_level(
    samples: &[f64],
    scale_factor: f64,
    band: usize,
    scratch_diffs: &mut [f64],
) -> (f64, bool) {
    // Convolve tap-by-tap (outer loop over taps, inner loop over samples) so each inner pass is a
    // contiguous SAXPY that vectorizes cleanly.
    let tables = &*SUBBAND_TABLES;
    let kernel = &tables.kernels[band];
    let num_taps = kernel.len();
    if samples.len() + 1 < num_taps + MIN_SUBBAND_OUT {
        return (0.0, false);
    }
    let num_out = samples.len() - num_taps + 1;
    let out = &mut scratch_diffs[..num_out];
    out.fill(0.0);
    for (tap, &k) in kernel.iter().enumerate() {
        let coef = k.algebraic_mul(scale_factor);
        let shifted = &samples[tap..tap + num_out];
        for (dst, &src) in out.iter_mut().zip(shifted.iter()) {
            *dst = (*dst).algebraic_add(coef.algebraic_mul(src));
        }
    }
    let mut total = 0.0f64;
    for &val in out.iter() {
        total = total.algebraic_add(val);
    }
    let (spread, _) = robust_noise(out, total / (num_out as f64));
    if !(spread > 0.0) {
        return (0.0, false);
    }
    (
        spread / tables.gains[band],
        autocorr_decays_at_long_lags(out),
    )
}

/// Estimates noise sigma (in scaled units) from the highest lower subband sitting on a flat noise
/// plateau.
fn lower_subband(samples: &[f64], scale_factor: f64, scratch_diffs: &mut [f64]) -> f64 {
    // Walk from highest lower subband (0.375 fs) downward; accept the first subband that decays at
    // long lags and does not rise above PLATEAU_RATIO times the next lower subband.
    let (mut level, mut decayed) = subband_level(samples, scale_factor, 0, scratch_diffs);
    for band in 1..=SUBBAND_CENTERS.len() {
        let (next_level, next_decayed) = if band < SUBBAND_CENTERS.len() {
            subband_level(samples, scale_factor, band, scratch_diffs)
        } else {
            (f64::INFINITY, false)
        };
        if decayed && level > 0.0 && level <= PLATEAU_RATIO * next_level {
            return level;
        }
        level = next_level;
        decayed = next_decayed;
    }
    0.0
}

/// Computes a lower subband's noise level and decay status over unmasked 17-sample windows.
fn subband_level_masked(
    samples: &[f64],
    codes: &[u8],
    scale_factor: f64,
    band: usize,
    min_valid: usize,
    scratch_diffs: &mut [f64],
    scratch_weights: &mut [f64],
) -> (f64, bool) {
    let tables = &*SUBBAND_TABLES;
    let kernel = &tables.kernels[band];
    let num_taps = kernel.len();
    if samples.len() + 1 < num_taps + MIN_SUBBAND_OUT {
        return (0.0, false);
    }
    let num_out = samples.len() - num_taps + 1;
    let out = &mut scratch_diffs[..num_out];
    let weights = &mut scratch_weights[..num_out];

    // Track the most recent non-CODE_ON_GRID sample to mark all-valid 17-sample windows in O(N).
    let mut last_bad = -1isize;
    for (sample_idx, &code) in codes[..num_taps - 1].iter().enumerate() {
        if code != CODE_ON_GRID {
            last_bad = sample_idx as isize;
        }
    }
    let mut num_valid = 0.0f64;
    for out_idx in 0..num_out {
        if codes[out_idx + num_taps - 1] != CODE_ON_GRID {
            last_bad = (out_idx + num_taps - 1) as isize;
        }
        let weight = if last_bad < (out_idx as isize) {
            1.0
        } else {
            0.0
        };
        weights[out_idx] = weight;
        num_valid = num_valid.algebraic_add(weight);
        out[out_idx] = 0.0f64;
    }
    if num_valid < (min_valid.max(MIN_SUBBAND_OUT) as f64) {
        return (0.0, false);
    }
    for (tap, &k) in kernel.iter().enumerate() {
        let coef = k.algebraic_mul(scale_factor);
        let shifted = &samples[tap..tap + num_out];
        for (dst, &src) in out.iter_mut().zip(shifted.iter()) {
            *dst = (*dst).algebraic_add(coef.algebraic_mul(src));
        }
    }
    let mut total = 0.0f64;
    for (dst, &w) in out.iter_mut().zip(weights.iter()) {
        *dst = (*dst).algebraic_mul(w);
        total = total.algebraic_add(*dst);
    }
    let (spread, _) = if num_valid == (num_out as f64) {
        robust_noise(out, total / num_valid)
    } else {
        robust_noise_weighted(out, weights, num_valid, total / num_valid)
    };
    if !(spread > 0.0) {
        return (0.0, false);
    }
    (
        spread / tables.gains[band],
        masked_autocorr_decays_at_long_lags(out, weights, num_valid),
    )
}

/// Masked counterpart of [`lower_subband`] for blocks with NaNs or escaped outliers.
fn lower_subband_masked(
    samples: &[f64],
    codes: &[u8],
    scale_factor: f64,
    min_valid: usize,
    scratch_diffs: &mut [f64],
    scratch_weights: &mut [f64],
) -> f64 {
    let (mut level, mut decayed) = subband_level_masked(
        samples,
        codes,
        scale_factor,
        0,
        min_valid,
        scratch_diffs,
        scratch_weights,
    );
    for band in 1..=SUBBAND_CENTERS.len() {
        let (next_level, next_decayed) = if band < SUBBAND_CENTERS.len() {
            subband_level_masked(
                samples,
                codes,
                scale_factor,
                band,
                min_valid,
                scratch_diffs,
                scratch_weights,
            )
        } else {
            (f64::INFINITY, false)
        };
        if decayed && level > 0.0 && level <= PLATEAU_RATIO * next_level {
            return level;
        }
        level = next_level;
        decayed = next_decayed;
    }
    0.0
}

/// Estimates an upper noise bound from robust first-difference spread divided by `sqrt(2)`.
///
/// Caps the 12th-difference estimate when dense step discontinuities ring through the 13-tap
/// kernel and inflate high-pass spread.
fn first_difference_cap(
    samples: &[f64],
    codes: &[u8],
    scale_factor: f64,
    scratch_diffs: &mut [f64],
) -> f64 {
    // Collect valid first differences from up to CAP_WINDOWS evenly spread windows, compute a
    // trimmed mean to reject large step jumps, then refine the MAD over CLIP_PASSES passes.
    let num_samples = samples.len();
    if num_samples < 3 {
        return 0.0;
    }
    let has_codes = !codes.is_empty();
    let (num_windows, window_len) = if num_samples - 1 > CAP_WINDOWS * CAP_WINDOW_LEN {
        (CAP_WINDOWS, CAP_WINDOW_LEN)
    } else {
        (1, num_samples - 1)
    };
    let num_diffs = num_windows * window_len;
    if num_diffs < 2 {
        return 0.0;
    }
    let diffs = &mut scratch_diffs[..num_diffs];
    let mut num_valid = 0usize;
    let mut sum_diffs = 0.0f64;
    for window_idx in 0..num_windows {
        let start = window_idx * (num_samples - 1 - window_len) / (num_windows - 1).max(1);
        for offset in 0..window_len {
            let sample_idx = start + offset;
            let diff_val = samples[sample_idx + 1]
                .algebraic_mul(scale_factor)
                .algebraic_sub(samples[sample_idx].algebraic_mul(scale_factor));
            if has_codes && (codes[sample_idx] | codes[sample_idx + 1]) != CODE_ON_GRID {
                continue;
            }
            diffs[num_valid] = diff_val;
            sum_diffs = sum_diffs.algebraic_add(diff_val);
            num_valid += 1;
        }
    }
    if num_valid < 2 {
        return 0.0;
    }
    let diffs = &diffs[..num_valid];
    let plain_mean = sum_diffs / (num_valid as f64);
    let mut abs_dev = 0.0f64;
    for &d in diffs {
        abs_dev = abs_dev.algebraic_add(d.algebraic_sub(plain_mean).abs());
    }
    let mut threshold = CLIP_SIGMAS * MAD_TO_SD * abs_dev / (num_valid as f64);
    let mut kept_sum = 0.0f64;
    let mut kept = 0usize;
    for &d in diffs {
        let inside = d.algebraic_sub(plain_mean).abs() <= threshold;
        kept_sum = kept_sum.algebraic_add(if inside { d } else { 0.0 });
        kept += usize::from(inside);
    }
    let trimmed_mean = if kept > 0 {
        kept_sum / (kept as f64)
    } else {
        plain_mean
    };
    let mut clipped_sum = 0.0f64;
    let mut clipped = 0usize;
    for _ in 0..CLIP_PASSES {
        clipped_sum = 0.0f64;
        clipped = 0;
        for &d in diffs {
            let dev = d.algebraic_sub(trimmed_mean).abs();
            let inside = dev <= threshold;
            clipped_sum = clipped_sum.algebraic_add(if inside { dev } else { 0.0 });
            clipped += usize::from(inside);
        }
        if clipped == 0 {
            return 0.0;
        }
        threshold = CLIP_SIGMAS * MAD_TO_SD * clipped_sum / (clipped as f64);
    }
    MAD_TO_SD * (clipped_sum / (clipped as f64)) / core::f64::consts::SQRT_2
}

// ---------------------------------------------------------------------------
// High-pass 12th-difference estimator (clean blocks)
// ---------------------------------------------------------------------------

/// Computes the first `count` scaled 12th differences of `samples` into `out` and returns their
/// sum.
fn twelfth_differences(samples: &[f64], scale_factor: f64, out: &mut [f64], count: usize) -> f64 {
    // Pair symmetric binomial coefficients and use zero-based offset slices so LLVM vectorizes
    // the stencil without bounds checks; scale each sample before summing to prevent float64
    // overflow on large-magnitude blocks.
    let t0 = &samples[..count];
    let t1 = &samples[1..count + 1];
    let t2 = &samples[2..count + 2];
    let t3 = &samples[3..count + 3];
    let t4 = &samples[4..count + 4];
    let t5 = &samples[5..count + 5];
    let t6 = &samples[6..count + 6];
    let t7 = &samples[7..count + 7];
    let t8 = &samples[8..count + 8];
    let t9 = &samples[9..count + 9];
    let t10 = &samples[10..count + 10];
    let t11 = &samples[11..count + 11];
    let t12 = &samples[12..count + 12];
    let out = &mut out[..count];

    let mut total = 0.0f64;
    for i in 0..count {
        let p0 = t0[i]
            .algebraic_mul(scale_factor)
            .algebraic_add(t12[i].algebraic_mul(scale_factor));
        let p1 = t1[i]
            .algebraic_mul(scale_factor)
            .algebraic_add(t11[i].algebraic_mul(scale_factor));
        let p2 = t2[i]
            .algebraic_mul(scale_factor)
            .algebraic_add(t10[i].algebraic_mul(scale_factor));
        let p3 = t3[i]
            .algebraic_mul(scale_factor)
            .algebraic_add(t9[i].algebraic_mul(scale_factor));
        let p4 = t4[i]
            .algebraic_mul(scale_factor)
            .algebraic_add(t8[i].algebraic_mul(scale_factor));
        let p5 = t5[i]
            .algebraic_mul(scale_factor)
            .algebraic_add(t7[i].algebraic_mul(scale_factor));
        let p6 = t6[i].algebraic_mul(scale_factor);
        let diff_val = p0
            .algebraic_sub(12.0f64.algebraic_mul(p1))
            .algebraic_add(66.0f64.algebraic_mul(p2))
            .algebraic_sub(220.0f64.algebraic_mul(p3))
            .algebraic_add(495.0f64.algebraic_mul(p4))
            .algebraic_sub(792.0f64.algebraic_mul(p5))
            .algebraic_add(924.0f64.algebraic_mul(p6));
        out[i] = diff_val;
        total = total.algebraic_add(diff_val);
    }
    total
}

/// Estimates white-noise standard deviation and whiteness gate share for a clean regular block.
///
/// Returns `(sigma, rho_share)` where `sigma` is in signal units (`0.0` if rejected) and
/// `rho_share` exceeds `NOISE_GATE` when the whiteness gate passes (`1.0` when a lower subband
/// sets `sigma`).
pub fn estimate_clean_noise(
    samples: &[f64],
    scale_exp: i32,
    scratch_diffs: &mut [f64],
    min_sigma: f64,
) -> (f64, f64) {
    // 1. Prescale into near-unit range; exit early if the leading HEAD_DIFFS 12th differences are
    //    far below min_sigma (fast path for smooth/clean signals).
    // 2. Compute full 12th differences and test lag-1, lag-2, and long-lag whiteness.
    // 3. If the top band fails (e.g. anti-alias stopband), search lower subbands for a noise
    //    plateau; finally cap the estimate using first differences against dense step ringing.
    if samples.len() < NOISE_ORDER + 2 {
        return (0.0, 0.0);
    }
    let num_diffs = samples.len() - NOISE_ORDER;
    let prescaled_buf;
    let (samples, scale_factor) = if scale_exp.abs() <= SCALE_LIMIT {
        (samples, pow2_exact(-scale_exp))
    } else {
        let (buf, factor) = prescale(samples, scale_exp);
        prescaled_buf = buf;
        (prescaled_buf.as_slice(), factor)
    };

    // Fast early exit on clean blocks using only the first HEAD_DIFFS differences.
    if min_sigma > 0.0 && num_diffs >= 2 * HEAD_DIFFS {
        let head_mean = twelfth_differences(samples, scale_factor, scratch_diffs, HEAD_DIFFS)
            / (HEAD_DIFFS as f64);
        let mut deviation = 0.0f64;
        for &d in &scratch_diffs[..HEAD_DIFFS] {
            deviation = deviation.algebraic_add(d.algebraic_sub(head_mean).abs());
        }
        let head_spread = MAD_TO_SD * deviation / (HEAD_DIFFS as f64);
        if ldexp(head_spread / SIGMA_GAIN, scale_exp) * LOWER_BAND_REACH * HEAD_MARGIN < min_sigma {
            return (0.0, 0.0);
        }
    }

    let sum_diffs = twelfth_differences(samples, scale_factor, scratch_diffs, num_diffs);
    let diffs = &mut scratch_diffs[..num_diffs];
    let (spread, rho) = robust_noise(diffs, sum_diffs / (num_diffs as f64));
    let mut sigma = spread / SIGMA_GAIN;
    let mut rho_share = rho / EXPECTED_WHITE_LAG1_AUTOCORR;
    let top_white = rho_share > NOISE_GATE && passes_lag2_and_long_lag_whiteness(diffs);
    if !top_white {
        if ldexp(sigma, scale_exp) * LOWER_BAND_REACH < min_sigma {
            return (0.0, 0.0);
        }
        sigma = lower_subband(samples, scale_factor, scratch_diffs);
        if !(ldexp(sigma, scale_exp) >= min_sigma) || !(sigma > 0.0) {
            return (0.0, 0.0);
        }
        rho_share = 1.0;
    }
    if rho_share > NOISE_GATE && ldexp(sigma, scale_exp) >= min_sigma {
        let cap = first_difference_cap(samples, &[], scale_factor, scratch_diffs);
        sigma = sigma.min(CAP_RATIO * cap);
    }
    (ldexp(sigma, scale_exp), rho_share)
}

// ---------------------------------------------------------------------------
// Masked-sample path (blocks with NaNs or escaped outliers)
// ---------------------------------------------------------------------------

/// Computes masked order-`k` differences (`k = 2` or `NOISE_ORDER`) of scaled samples.
///
/// A difference is valid (weight `1.0`) iff all `order + 1` samples in its window have
/// `CODE_ON_GRID`; otherwise both the difference and weight are written as `0.0`.
///
/// Returns `(num_diffs, num_valid, sum_diffs)`.
fn masked_differences(
    samples: &[f64],
    codes: &[u8],
    scale_factor: f64,
    order: usize,
    scratch_diffs: &mut [f64],
    scratch_weights: &mut [f64],
) -> (usize, f64, f64) {
    if samples.len() < order + 2 {
        return (0, 0.0, 0.0);
    }
    let num_diffs = samples.len() - order;
    let has_codes = !codes.is_empty();
    let mut num_valid = 0.0f64;
    let mut sum_diffs = 0.0f64;
    let mut last_bad = -1isize;
    if has_codes {
        for (sample_idx, &code) in codes[..order].iter().enumerate() {
            if code != CODE_ON_GRID {
                last_bad = sample_idx as isize;
            }
        }
    }
    for diff_idx in 0..num_diffs {
        if has_codes && codes[diff_idx + order] != CODE_ON_GRID {
            last_bad = (diff_idx + order) as isize;
        }
        let mut diff_val = 0.0f64;
        if order == 2 {
            diff_val = samples[diff_idx + 2]
                .algebraic_mul(scale_factor)
                .algebraic_sub(
                    2.0f64.algebraic_mul(samples[diff_idx + 1].algebraic_mul(scale_factor)),
                )
                .algebraic_add(samples[diff_idx].algebraic_mul(scale_factor));
        } else {
            for (j, &coef) in NOISE_COEFS.iter().enumerate() {
                diff_val = diff_val.algebraic_add(
                    coef.algebraic_mul(samples[diff_idx + j].algebraic_mul(scale_factor)),
                );
            }
        }
        let is_valid = last_bad < (diff_idx as isize);
        let (written_diff, weight) = if is_valid {
            (diff_val, 1.0)
        } else {
            (0.0, 0.0)
        };
        scratch_diffs[diff_idx] = written_diff;
        scratch_weights[diff_idx] = weight;
        num_valid = num_valid.algebraic_add(weight);
        sum_diffs = sum_diffs.algebraic_add(written_diff);
    }
    (num_diffs, num_valid, sum_diffs)
}

/// Estimates white-noise parameters for a regular block containing NaNs or escaped outliers.
pub fn estimate_masked_noise(
    samples: &[f64],
    codes: &[u8],
    scale_exp: i32,
    min_valid: usize,
    scratch_diffs: &mut [f64],
    scratch_weights: &mut [f64],
    min_sigma: f64,
) -> (f64, f64) {
    // Prefer the full 12th-difference pipeline (with whiteness checks, lower-subband fallback, and
    // first-difference cap) when enough 13-sample windows are unmasked; otherwise fall back to 2nd
    // differences over unmasked triplets.
    let prescaled_buf;
    let (samples, scale_factor) = if scale_exp.abs() <= SCALE_LIMIT {
        (samples, pow2_exact(-scale_exp))
    } else {
        let (buf, factor) = prescale(samples, scale_exp);
        prescaled_buf = buf;
        (prescaled_buf.as_slice(), factor)
    };
    let (num_diffs, num_valid, sum_diffs) = masked_differences(
        samples,
        codes,
        scale_factor,
        NOISE_ORDER,
        scratch_diffs,
        scratch_weights,
    );
    let min_req = min_valid.max(2) as f64;
    if num_valid >= min_req {
        let (mut sigma, mut rho_share) = weighted_spread(
            &mut scratch_diffs[..num_diffs],
            &scratch_weights[..num_diffs],
            num_valid,
            sum_diffs,
            scale_exp,
            SIGMA_GAIN,
            EXPECTED_WHITE_LAG1_AUTOCORR,
        );
        let top_white = rho_share > NOISE_GATE
            && passes_masked_whiteness(
                &scratch_diffs[..num_diffs],
                &scratch_weights[..num_diffs],
                num_valid,
            );
        if !top_white {
            if sigma * LOWER_BAND_REACH < min_sigma {
                return (0.0, 0.0);
            }
            let sub_sigma = lower_subband_masked(
                samples,
                codes,
                scale_factor,
                min_valid,
                scratch_diffs,
                scratch_weights,
            );
            sigma = ldexp(sub_sigma, scale_exp);
            if !(sigma >= min_sigma) || !(sigma > 0.0) {
                return (0.0, 0.0);
            }
            rho_share = 1.0;
        }
        if rho_share > NOISE_GATE && sigma >= min_sigma {
            let cap = first_difference_cap(samples, codes, scale_factor, scratch_diffs);
            sigma = sigma.min(ldexp(CAP_RATIO * cap, scale_exp));
        }
        return (sigma, rho_share);
    }

    // Dense gaps: fall back to 2nd differences over unmasked 3-sample windows.
    let (num_diffs, num_valid, sum_diffs) = masked_differences(
        samples,
        codes,
        scale_factor,
        2,
        scratch_diffs,
        scratch_weights,
    );
    if num_valid < min_req {
        return (0.0, 0.0);
    }
    weighted_spread(
        &mut scratch_diffs[..num_diffs],
        &scratch_weights[..num_diffs],
        num_valid,
        sum_diffs,
        scale_exp,
        DIVIDED_DIFF_GAIN,
        DIVIDED_DIFF_WHITE_RHO,
    )
}

// ---------------------------------------------------------------------------
// Irregular-timestamp path (cadence & second divided differences)
// ---------------------------------------------------------------------------

/// Determines a block's single-scan interval window if nearly all intervals follow one cadence.
///
/// Returns `(lower, upper, share)` where intervals strictly in `(lower, upper)` represent one scan
/// and `share` is their fraction of all intervals. When `share < CADENCE_SHARE` or no positive
/// cadence exists, returns `(0, 0, share)`.
pub fn cadence(ticks: &[i64]) -> (i64, i64, f64) {
    let (_, lower, upper, num_one_scan) = detect_scan_interval(ticks);
    if upper == 0 {
        return (0, 0, 0.0);
    }
    let num_intervals = ticks.len() - 1;
    let share = (num_one_scan as f64) / (num_intervals as f64);
    if share < CADENCE_SHARE {
        return (0, 0, share);
    }
    (lower, upper, share)
}

/// Estimates white-noise parameters on irregular timestamps via normalized 2nd divided
/// differences.
///
/// A triplet is valid iff all three samples are unmasked (when `codes` is non-empty) and both
/// adjacent time intervals lie strictly in `(lower, upper)`.
#[allow(clippy::too_many_arguments)]
pub fn estimate_irregular_noise(
    samples: &[f64],
    codes: &[u8],
    ticks: &[i64],
    lower: i64,
    upper: i64,
    scale_exp: i32,
    min_valid: usize,
    scratch_diffs: &mut [f64],
    scratch_weights: &mut [f64],
) -> (f64, f64) {
    // For intervals a (before) and b (after), sqrt(6) * (b*x0 + a*x2 - (a+b)*x1) /
    // sqrt((a+b)^2 + a^2 + b^2) annihilates any linear trend and has variance 6 * sigma^2 on white
    // noise.
    if samples.len() < 4 {
        return (0.0, 0.0);
    }
    let num_diffs = samples.len() - 2;
    let prescaled_buf;
    let (samples, scale_factor) = if scale_exp.abs() <= SCALE_LIMIT {
        (samples, pow2_exact(-scale_exp))
    } else {
        let (buf, factor) = prescale(samples, scale_exp);
        prescaled_buf = buf;
        (prescaled_buf.as_slice(), factor)
    };
    let has_codes = !codes.is_empty();
    let diffs = &mut scratch_diffs[..num_diffs];
    let weights = &mut scratch_weights[..num_diffs];
    let mut num_valid = 0.0f64;
    let mut sum_diffs = 0.0f64;

    for diff_idx in 0..num_diffs {
        let mut is_valid = true;
        if has_codes {
            is_valid =
                (codes[diff_idx] | codes[diff_idx + 1] | codes[diff_idx + 2]) == CODE_ON_GRID;
        }
        let before = ticks[diff_idx + 1] - ticks[diff_idx];
        let after = ticks[diff_idx + 2] - ticks[diff_idx + 1];
        is_valid &= before > lower && before < upper && after > lower && after < upper;

        let after_f = after as f64;
        let before_f = before as f64;
        let span = after_f.algebraic_add(before_f);
        let norm = (span
            .algebraic_mul(span)
            .algebraic_add(after_f.algebraic_mul(after_f))
            .algebraic_add(before_f.algebraic_mul(before_f)))
        .max(1.0)
        .sqrt();
        let first = samples[diff_idx].algebraic_mul(scale_factor);
        let middle = samples[diff_idx + 1].algebraic_mul(scale_factor);
        let last = samples[diff_idx + 2].algebraic_mul(scale_factor);
        let raw_diff = DIVIDED_DIFF_GAIN
            * (after_f
                .algebraic_mul(first)
                .algebraic_add(before_f.algebraic_mul(last))
                .algebraic_sub(span.algebraic_mul(middle)))
            / norm;
        let (diff_val, weight) = if is_valid {
            (raw_diff, 1.0)
        } else {
            (0.0, 0.0)
        };
        diffs[diff_idx] = diff_val;
        weights[diff_idx] = weight;
        num_valid = num_valid.algebraic_add(weight);
        sum_diffs = sum_diffs.algebraic_add(diff_val);
    }

    if num_valid < (min_valid.max(2) as f64) {
        return (0.0, 0.0);
    }
    weighted_spread(
        diffs,
        weights,
        num_valid,
        sum_diffs,
        scale_exp,
        DIVIDED_DIFF_GAIN,
        DIVIDED_DIFF_WHITE_RHO,
    )
}

// ---------------------------------------------------------------------------
// Entry point
// ---------------------------------------------------------------------------

/// Estimates a block's white-noise standard deviation and whiteness gate share.
///
/// `codes` is empty if every sample is on-grid; `ticks` is empty for regular/untimed blocks.
/// Returns `(sigma, rho_share)` in signal units.
pub fn estimate_block_noise(
    samples: &[f64],
    codes: &[u8],
    ticks: &[i64],
    scale_exp: i32,
    scratch_diffs: &mut [f64],
    scratch_weights: &mut [f64],
    min_sigma: f64,
) -> (f64, f64) {
    // Dispatch to the clean regular estimator, masked regular estimator, or irregular-timestamp
    // estimator (gated on having a dominant single-scan cadence).
    if ticks.is_empty() {
        if codes.is_empty() {
            return estimate_clean_noise(samples, scale_exp, scratch_diffs, min_sigma);
        }
        return estimate_masked_noise(
            samples,
            codes,
            scale_exp,
            samples.len() / 2,
            scratch_diffs,
            scratch_weights,
            min_sigma,
        );
    }
    let (lower, upper, _) = cadence(ticks);
    if upper == 0 {
        return (0.0, 0.0);
    }
    estimate_irregular_noise(
        samples,
        codes,
        ticks,
        lower,
        upper,
        scale_exp,
        MIN_ONE_SCAN_TRIPLETS,
        scratch_diffs,
        scratch_weights,
    )
}

/// Estimates a series' white-noise standard deviation and whiteness gate share.
///
/// Standalone entry point for callers outside the block encoder (such as `signewton.prune`).
/// Automatically detects regular vs. irregular timestamps from `ticks` (pass `&[]` for
/// regular/untimed data), masks non-finite values with forward-held finite values, and
/// delegates to [`estimate_block_noise`] with `min_sigma = 0.0`.
///
/// Returns `(sigma, rho_share)` in signal units. Callers should gate on
/// `rho_share > NOISE_GATE` to treat the estimate as active white noise.
pub fn estimate_series_noise(samples: &[f64], ticks: &[i64]) -> (f64, f64) {
    const MIN_LEN: usize = 128;
    let n = samples.len();
    if n < MIN_LEN || (!ticks.is_empty() && ticks.len() != n) {
        return (0.0, 0.0);
    }

    let mut finite_min = f64::INFINITY;
    let mut finite_max = f64::NEG_INFINITY;
    let mut has_nonfinite = false;
    for &x in samples {
        if x.is_finite() {
            if x < finite_min {
                finite_min = x;
            }
            if x > finite_max {
                finite_max = x;
            }
        } else {
            has_nonfinite = true;
        }
    }
    if !finite_min.is_finite() || finite_max <= finite_min {
        return (0.0, 0.0);
    }

    // Match the block encoder's regular-vs-irregular dispatch: exact constant positive step
    // takes the regular 12th-difference path; irregular ticks go through the 90% cadence gate.
    let regular_ticks = if ticks.is_empty() {
        true
    } else {
        let step = ticks[1].saturating_sub(ticks[0]);
        step > 0 && ticks.windows(2).all(|w| w[1].saturating_sub(w[0]) == step)
    };
    let effective_ticks: &[i64] = if regular_ticks { &[] } else { ticks };

    let mut diffs = vec![0.0; n];
    let mut weights = vec![0.0; n];
    let scale_exp = crate::grids::span_binary_exponent(finite_min, finite_max);

    if !has_nonfinite {
        return estimate_block_noise(
            samples,
            &[],
            effective_ticks,
            scale_exp,
            &mut diffs,
            &mut weights,
            0.0,
        );
    }

    let mut codes = Vec::with_capacity(n);
    let mut held = Vec::with_capacity(n);
    let mut last_finite = 0.0;
    for &x in samples {
        if x.is_finite() {
            codes.push(CODE_ON_GRID);
            held.push(x);
            last_finite = x;
        } else {
            codes.push(CODE_NAN);
            held.push(last_finite);
        }
    }
    estimate_block_noise(
        &held,
        &codes,
        effective_ticks,
        scale_exp,
        &mut diffs,
        &mut weights,
        0.0,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::grids::span_binary_exponent;

    /// Deterministic PRNG for noise unit tests (SplitMix64 + Box-Muller).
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

        fn uniform(&mut self) -> f64 {
            ((self.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
        }

        fn normal(&mut self) -> f64 {
            let u1 = self.uniform().max(1e-300);
            let u2 = self.uniform();
            (-2.0 * u1.ln()).sqrt() * (2.0 * PI * u2).cos()
        }

        fn range_i64(&mut self, lo: i64, hi_exclusive: i64) -> i64 {
            let span = (hi_exclusive - lo) as u64;
            lo + (self.next_u64() % span) as i64
        }
    }

    #[test]
    fn constants_match_definitions() {
        assert!((MAD_TO_SD - (PI / 2.0).sqrt()).abs() < 1e-15);
        assert!((SIGMA_GAIN - 2_704_156.0f64.sqrt()).abs() < 1e-12);
        assert!((DIVIDED_DIFF_GAIN - 6.0f64.sqrt()).abs() < 1e-15);
    }

    #[test]
    fn clean_sine_rejected_by_noise_estimator() {
        let samples: Vec<f64> = (0..512).map(|i| (i as f64 * 0.05).sin()).collect();
        let mut diffs = vec![0.0f64; samples.len()];
        let (sigma, rho) = estimate_clean_noise(&samples, 1, &mut diffs, 1e-4);
        assert_eq!(sigma, 0.0);
        assert_eq!(rho, 0.0);
    }

    #[test]
    fn noise_scale_extremes() {
        let mut rng = Rng::new(1001);
        let mut x: Vec<f64> = (0..1000).map(|_| rng.normal()).collect();
        let max_abs = x.iter().map(|v| v.abs()).fold(0.0f64, f64::max);
        for v in &mut x {
            *v /= max_abs;
        }
        let lo = x.iter().copied().fold(f64::INFINITY, f64::min);
        let hi = x.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let mut d = vec![0.0f64; x.len()];
        let (ref_sigma, ref_rho) =
            estimate_clean_noise(&x, span_binary_exponent(lo, hi), &mut d, 0.0);
        assert!(ref_rho > NOISE_GATE);

        for k in [-1060, -1000, 1000, 1023] {
            let y: Vec<f64> = x.iter().map(|&v| ldexp(v, k)).collect();
            let y_lo = y.iter().copied().fold(f64::INFINITY, f64::min);
            let y_hi = y.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let (sigma, rho) =
                estimate_clean_noise(&y, span_binary_exponent(y_lo, y_hi), &mut d, 0.0);
            if k > -1050 {
                assert_eq!(rho, ref_rho, "rho differed at scale 2^{k}");
                assert_eq!(sigma, ldexp(ref_sigma, k), "sigma differed at scale 2^{k}");
            } else {
                assert!(rho > NOISE_GATE, "subnormal noise should still gate");
            }
        }
    }

    #[test]
    fn robust_noise_floors_by_quietest_window() {
        let mut rng = Rng::new(7);
        let mut x = Vec::with_capacity(1200);
        for _ in 0..600 {
            x.push(rng.normal() * 0.01);
        }
        for _ in 0..600 {
            x.push(rng.normal());
        }
        let lo = x.iter().copied().fold(f64::INFINITY, f64::min);
        let hi = x.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let mut d = vec![0.0f64; x.len()];
        let (sigma, rho) = estimate_clean_noise(&x, span_binary_exponent(lo, hi), &mut d, 0.0);
        let expected = 0.01 / QUIET_RATIO;
        assert!(rho > NOISE_GATE);
        assert!(
            (sigma - expected).abs() / expected < 0.15,
            "sigma={sigma}, expected≈{expected}"
        );
    }

    #[test]
    fn robust_noise_unbiased_on_steady_noise() {
        for (n, tol) in [(1000usize, 0.12), (16_000, 0.04), (65_536, 0.04)] {
            let mut rng = Rng::new(n as u64 + 42);
            let x: Vec<f64> = (0..n).map(|_| rng.normal()).collect();
            let lo = x.iter().copied().fold(f64::INFINITY, f64::min);
            let hi = x.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let mut d = vec![0.0f64; n];
            let (sigma, rho) = estimate_clean_noise(&x, span_binary_exponent(lo, hi), &mut d, 0.0);
            assert!(rho > NOISE_GATE);
            assert!(
                (sigma - 1.0).abs() < tol,
                "n={n}: sigma={sigma} drifted from 1.0 by more than {tol}"
            );
        }
    }

    #[test]
    fn divided_difference_unbiased_for_any_intervals() {
        let mut rng = Rng::new(13);
        let n = 50_000;
        let mut ticks = Vec::with_capacity(n);
        let mut cur = 0i64;
        for _ in 0..n {
            cur += rng.range_i64(510, 1490);
            ticks.push(cur);
        }
        let x: Vec<f64> = (0..n).map(|_| rng.normal()).collect();
        let lo = x.iter().copied().fold(f64::INFINITY, f64::min);
        let hi = x.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let mut d = vec![0.0f64; n];
        let mut w = vec![0.0f64; n];
        let (sigma, rho) = estimate_irregular_noise(
            &x,
            &[],
            &ticks,
            500,
            1500,
            span_binary_exponent(lo, hi),
            0,
            &mut d,
            &mut w,
        );
        assert!(rho > NOISE_GATE);
        assert!(
            (sigma - 1.0).abs() < 0.03,
            "irregular sigma={sigma}, expected≈1.0"
        );
    }

    #[test]
    fn irregular_cancels_slopes_across_unequal_intervals() {
        let mut rng = Rng::new(6);
        let n = 1000;
        let ticks: Vec<i64> = (0..n as i64)
            .map(|i| i * 1000 + rng.range_i64(-200, 201))
            .collect();
        let noisy: Vec<f64> = ticks
            .iter()
            .map(|&t| 0.001 * (t as f64) + 0.01 * rng.normal())
            .collect();
        let lo = noisy.iter().copied().fold(f64::INFINITY, f64::min);
        let hi = noisy.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let k = span_binary_exponent(lo, hi);
        let (lower, upper, _) = cadence(&ticks);
        assert!(upper > 0);
        let mut d = vec![0.0f64; n];
        let mut w = vec![0.0f64; n];
        let (sigma, rho) =
            estimate_irregular_noise(&noisy, &[], &ticks, lower, upper, k, 0, &mut d, &mut w);
        assert!(rho > NOISE_GATE);
        assert!((sigma - 0.01).abs() < 0.0015, "sigma={sigma}");
        let (clean_sigma, _) = estimate_clean_noise(&noisy, k, &mut d, 0.0);
        assert!(clean_sigma > 5.0 * sigma);
    }

    #[test]
    fn rejects_near_nyquist_tones_and_detects_bandlimited_noise() {
        let mut rng = Rng::new(42);
        let n = 1000;
        let mut codes = vec![0u8; n];
        codes[100] = 1;
        codes[450] = 1;
        codes[800] = 1;
        let mut d = vec![0.0f64; n];
        let mut w = vec![0.0f64; n];

        // Near-Nyquist pure tones (0.44 Fs and 0.48 Fs) must not gate as white noise.
        for freq in [0.44, 0.48] {
            let tone: Vec<f64> = (0..n)
                .map(|i| (2.0 * PI * freq * (i as f64)).sin())
                .collect();
            let lo = tone.iter().copied().fold(f64::INFINITY, f64::min);
            let hi = tone.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let k = span_binary_exponent(lo, hi);
            let (sig_c, rho_c) = estimate_clean_noise(&tone, k, &mut d, 0.0);
            assert!(
                rho_c <= NOISE_GATE && sig_c == 0.0,
                "clean tone freq={freq} gated"
            );
            let (sig_m, rho_m) = estimate_masked_noise(&tone, &codes, k, 500, &mut d, &mut w, 0.0);
            assert!(
                rho_m <= NOISE_GATE && sig_m == 0.0,
                "masked tone freq={freq} gated"
            );
        }

        // Band-limited white noise (sinc lowpass at ~0.35 Fs) triggers lower-subband detection.
        let white: Vec<f64> = (0..1064).map(|_| 0.01 * rng.normal()).collect();
        let mut kernel = Vec::with_capacity(65);
        let mut sum_h = 0.0;
        for idx in 0..65 {
            let m = (idx as f64) - 32.0;
            let sinc = if m == 0.0 {
                1.0
            } else {
                let x = 2.0 * 0.35 * PI * m;
                x.sin() / x
            };
            let hann = 0.5 * (1.0 - (2.0 * PI * (idx as f64) / 64.0).cos());
            let val = sinc * hann;
            kernel.push(val);
            sum_h += val;
        }
        for v in &mut kernel {
            *v /= sum_h;
        }
        let bandlimited: Vec<f64> = (0..n)
            .map(|i| {
                kernel
                    .iter()
                    .enumerate()
                    .map(|(j, &h)| white[i + j] * h)
                    .sum::<f64>()
            })
            .collect();
        let lo = bandlimited.iter().copied().fold(f64::INFINITY, f64::min);
        let hi = bandlimited
            .iter()
            .copied()
            .fold(f64::NEG_INFINITY, f64::max);
        let k_bl = span_binary_exponent(lo, hi);
        let (sig_clean, rho_clean) = estimate_clean_noise(&bandlimited, k_bl, &mut d, 0.0);
        let (sig_masked, rho_masked) =
            estimate_masked_noise(&bandlimited, &codes, k_bl, 500, &mut d, &mut w, 0.0);
        assert!(rho_clean > NOISE_GATE && sig_clean > 0.002);
        assert!(rho_masked > NOISE_GATE);
        assert!(
            (sig_masked - sig_clean).abs() / sig_clean < 0.15,
            "sig_masked={sig_masked} vs sig_clean={sig_clean}"
        );
    }

    #[test]
    fn cadence_window_and_jittered_clocks() {
        let scans: Vec<i64> = (0..5000).map(|i| i * 1000).collect();
        assert_eq!(cadence(&scans), (500, 1500, 1.0));
        let step7: Vec<i64> = (0..1000).map(|i| i * 7).collect();
        let (lo7, hi7, _) = cadence(&step7);
        assert_eq!((lo7, hi7), (3, 11));
        assert_eq!(cadence(&[0i64; 10]), (0, 0, 0.0));
        let huge: Vec<i64> = (0..20i64).map(|i| i.wrapping_shl(62)).collect();
        assert_eq!(cadence(&huge).1, 0);

        // Jittered clocks (±20% uniform, 15% Gaussian, 10% exponential delay) keep cadence.
        let mut rng = Rng::new(8);
        let mut j_unif: Vec<i64> = scans
            .iter()
            .map(|&t| t + rng.range_i64(-200, 201))
            .collect();
        j_unif.sort_unstable();
        assert!(cadence(&j_unif).2 > 0.95);

        let mut j_norm: Vec<i64> = scans
            .iter()
            .map(|&t| t + (rng.normal() * 150.0) as i64)
            .collect();
        j_norm.sort_unstable();
        assert!(cadence(&j_norm).2 > 0.95);

        // 5% dropped scans keep the floor; 20% dropped or every 8th dropped lose it.
        let kept95: Vec<i64> = scans
            .iter()
            .copied()
            .filter(|_| rng.uniform() >= 0.05)
            .collect();
        assert!(cadence(&kept95).1 > 0);

        let kept80: Vec<i64> = scans
            .iter()
            .copied()
            .filter(|_| rng.uniform() >= 0.20)
            .collect();
        assert_eq!(cadence(&kept80).1, 0);

        let drop8: Vec<i64> = scans.iter().copied().filter(|&t| t % 8000 != 0).collect();
        assert_eq!(cadence(&drop8).1, 0);
        let drop16: Vec<i64> = scans.iter().copied().filter(|&t| t % 16000 != 0).collect();
        assert!(cadence(&drop16).1 > 0);
    }

    #[test]
    fn estimate_series_noise_handles_regular_irregular_nans_and_short() {
        let mut rng = Rng(12345);
        let n = 1000;
        let noise_vals: Vec<f64> = (0..n)
            .map(|i| 50.0 + 0.01 * i as f64 + 2.0 * rng.normal())
            .collect();

        // Regular untimed and regular timed take the same 12th-diff path.
        let reg_ticks: Vec<i64> = (0..n as i64).map(|i| i * 1_000_000).collect();
        let (s_untimed, r_untimed) = estimate_series_noise(&noise_vals, &[]);
        let (s_timed, r_timed) = estimate_series_noise(&noise_vals, &reg_ticks);
        assert_eq!(s_untimed, s_timed);
        assert_eq!(r_untimed, r_timed);
        assert!(r_untimed > NOISE_GATE);
        assert!((s_untimed - 2.0).abs() < 0.15, "got {s_untimed}");

        // Smooth sine is rejected by the whiteness gate.
        let sine: Vec<f64> = (0..n).map(|i| (2.0 * PI * 0.05 * i as f64).sin()).collect();
        let (_, r_sine) = estimate_series_noise(&sine, &reg_ticks);
        assert!(
            r_sine <= NOISE_GATE,
            "expected sine rejected, got rho={r_sine}"
        );

        // Non-finite gaps (long interior, leading, inf, dense, and jittered + long gap) are masked.
        let n_long = 3600;
        let long_vals: Vec<f64> = (0..n_long).map(|_| 50.0 + 2.0 * rng.normal()).collect();
        let long_ticks: Vec<i64> = (0..n_long as i64).map(|i| i * 1_000_000).collect();

        let mut long_nan = long_vals.clone();
        for x in &mut long_nan[100..700] {
            *x = f64::NAN;
        }
        let (s_long, r_long) = estimate_series_noise(&long_nan, &long_ticks);
        assert!(r_long > NOISE_GATE);
        assert!((s_long - 2.0).abs() < 0.2, "long NaN gap got {s_long}");

        let mut lead_nan = long_vals.clone();
        for x in &mut lead_nan[0..200] {
            *x = f64::INFINITY;
        }
        let (s_lead, r_lead) = estimate_series_noise(&lead_nan, &long_ticks);
        assert!(r_lead > NOISE_GATE);
        assert!((s_lead - 2.0).abs() < 0.2, "leading Inf gap got {s_lead}");

        let mut dense_nan = long_vals.clone();
        for i in (0..n_long).step_by(2) {
            dense_nan[i] = f64::NAN;
        }
        let (s_dense, _) = estimate_series_noise(&dense_nan, &long_ticks);
        assert_eq!(s_dense, 0.0, "every-second-sample NaN should return 0");

        let mut jit_ticks = Vec::with_capacity(n_long);
        let mut t_acc: i64 = 0;
        for _ in 0..n_long {
            jit_ticks.push(t_acc);
            t_acc += 800_000 + (rng.uniform() * 400_000.0) as i64;
        }
        let (s_jit_nan, r_jit_nan) = estimate_series_noise(&long_nan, &jit_ticks);
        assert!(r_jit_nan > NOISE_GATE);
        assert!(
            (s_jit_nan - 2.0).abs() < 0.25,
            "jittered + long NaN gap got {s_jit_nan}"
        );

        // Short series (< 128) returns (0, 0).
        assert_eq!(estimate_series_noise(&noise_vals[..64], &[]), (0.0, 0.0));
    }
}
