// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Garry Boyer
//! Independent checks of the encoder's documented guarantees (docs/ENCODER.md §6), shared by
//! the cargo property tests (`tests/roundtrip_and_fuzz.rs`) and the libFuzzer targets
//! (`rust/fuzz/fuzz_targets/*.rs`, via `#[path]`).
//!
//! These mirror `fluxcode.verify` (the Python oracle) closely enough that a failure here is a
//! guarantee violation, not a checker quirk:
//! - every finite sample within `max(range / (2^min_bits - 1/2), absolute_tolerance)`
//!   (`range / 65535` at 16 bits, the index budget);
//! - with no target, blocks the noise floor can't touch within
//!   `max(range / (2^max_bits - 1/2), absolute_tolerance)` (likewise at 16 bits);
//! - non-finite values decode as themselves, finite ones finite;
//! - exact times stay exact, rounded ones move at most `1.02 e` mean intervals with at most 1 in
//!   20 moving more than `e` of their own interval, and the series stays non-decreasing;
//! - decoded data is a fixed point (no target): re-encoding keeps every value, and the third
//!   encode's bytes equal the second's.
//!
//! Errors and ranges are evaluated at half scale so blocks spanning `±f64::MAX` never overflow.
//! Each check returns `Err(message)` instead of panicking, so callers can add context.

// `!(err <= bound)` deliberately fails NaN errors too, as in the crate itself.
#![allow(dead_code, clippy::neg_cmp_op_on_partial_ord)]

use fluxcode_core::compress::ResidualLayout;
use fluxcode_core::decoder::{decode_group, decompress_body, ParsedGroup};
use fluxcode_core::encoder::EncodeParams;
use fluxcode_core::format::{
    get_int16, get_uint32, grid_exponents_start, grid_scales_start, BLOCK_FLAG_DECIMAL,
    BLOCK_FLAG_SCALED,
};
use fluxcode_core::group::encode_group;

/// `fluxcode.verify.NOISE_FLOOR_MIN_SAMPLES`: blocks shorter than this never get a noise floor.
pub const NOISE_FLOOR_MIN_SAMPLES: usize = 128;
/// `fluxcode.verify.TIME_SLACK`: rounded times may move up to `1.02 e` mean intervals.
pub const TIME_SLACK: f64 = 1.02;

/// Distance from `x` to the next float64 away from zero (or toward zero at `f64::MAX`).
fn spacing(x: f64) -> f64 {
    let a = x.abs();
    if !a.is_finite() {
        return 0.0;
    }
    let up = a.next_up();
    if up.is_finite() {
        up - a
    } else {
        a - a.next_down()
    }
}

/// Divisor of a block's range in the error bound at `bits`: 2^bits - 1/2, except at 16 bits,
/// where the index budget is 65,535 steps, so the snapped step's half-step error is only bounded
/// by range / 65,535 (`fluxcode.verify` `bits_divisor`).
fn bits_divisor(bits: u8) -> f64 {
    if bits >= 16 {
        65535.0
    } else {
        2f64.powi(i32::from(bits)) - 0.5
    }
}

/// Settings an encode used, as far as the guarantees depend on them.
#[derive(Clone, Copy)]
pub struct Settings<'a> {
    pub params: &'a EncodeParams,
    /// The caller's absolute tolerance (`tol_step / 2`), or a per-series override.
    pub absolute_tolerance: f64,
}

impl<'a> Settings<'a> {
    pub fn new(params: &'a EncodeParams) -> Self {
        Self {
            params,
            absolute_tolerance: params.tol_step / 2.0,
        }
    }
}

/// Checks value guarantees of one block: `orig` as given, `got` as decoded.
pub fn check_block_values(orig: &[f64], got: &[f64], s: &Settings<'_>) -> Result<(), String> {
    if orig.len() != got.len() {
        return Err(format!("{} samples decoded as {}", orig.len(), got.len()));
    }
    let (mut lo, mut hi, mut magnitude) = (f64::INFINITY, f64::NEG_INFINITY, 0.0f64);
    for (i, (&x, &y)) in orig.iter().zip(got).enumerate() {
        if x.is_nan() {
            if !y.is_nan() {
                return Err(format!("sample {i}: NaN decoded as {y:?}"));
            }
        } else if x.is_infinite() {
            if y.to_bits() != x.to_bits() {
                return Err(format!("sample {i}: {x:?} decoded as {y:?}"));
            }
        } else {
            if !y.is_finite() {
                return Err(format!("sample {i}: finite {x:?} decoded as {y:?}"));
            }
            lo = lo.min(x);
            hi = hi.max(x);
            magnitude = magnitude.max(x.abs()).max(y.abs());
        }
    }
    if lo > hi {
        return Ok(()); // no finite samples
    }
    let half_range = hi / 2.0 - lo / 2.0;
    let half_ulps = 2.0 * spacing(magnitude);
    let tol_half = s.absolute_tolerance / 2.0;
    let p = s.params;
    let range_half = (half_range / bits_divisor(p.min_bits)).max(tol_half);
    let fine =
        p.target_bits == 0.0 && (p.noise_factor == 0.0 || orig.len() < NOISE_FLOOR_MIN_SAMPLES);
    let fine_half = (half_range / bits_divisor(p.max_bits)).max(tol_half);
    for (i, (&x, &y)) in orig.iter().zip(got).enumerate() {
        if !x.is_finite() {
            continue;
        }
        let err_half = (y / 2.0 - x / 2.0).abs();
        if !(err_half <= range_half + half_ulps) {
            return Err(format!(
                "range_bound: sample {i} {x:?} decoded as {y:?}: error {:e} over \
                 max(range / (2^{} - 1/2), tol) = {:e}",
                2.0 * err_half,
                p.min_bits,
                2.0 * range_half
            ));
        }
        if fine && !(err_half <= fine_half + half_ulps) {
            return Err(format!(
                "fine_bound: sample {i} {x:?} decoded as {y:?}: error {:e} over \
                 max(range / (2^{} - 1/2), tol) = {:e}",
                2.0 * err_half,
                p.max_bits,
                2.0 * fine_half
            ));
        }
    }
    Ok(())
}

/// Checks value guarantees block by block.
pub fn check_values(
    orig: &[f64],
    got: &[f64],
    block_sizes: &[i64],
    s: &Settings<'_>,
) -> Result<(), String> {
    if orig.len() != got.len() {
        return Err(format!("{} samples decoded as {}", orig.len(), got.len()));
    }
    let mut off = 0usize;
    for (b, &sz) in block_sizes.iter().enumerate() {
        let end = off + sz as usize;
        check_block_values(&orig[off..end], &got[off..end], s)
            .map_err(|e| format!("block {b}: {e}"))?;
        off = end;
    }
    Ok(())
}

/// Checks time guarantees: `time_error` is the effective one (0 when times weren't snapped).
pub fn check_times(
    given: &[i64],
    got: &[i64],
    block_sizes: &[i64],
    time_error: f64,
) -> Result<(), String> {
    if given.len() != got.len() {
        return Err(format!("{} times decoded as {}", given.len(), got.len()));
    }
    if let Some(i) = got.windows(2).position(|w| w[1] < w[0]) {
        return Err(format!("decoded time of sample {} decreases", i + 1));
    }
    let mut off = 0usize;
    for (b, &sz) in block_sizes.iter().enumerate() {
        let end = off + sz as usize;
        let (g, d) = (&given[off..end], &got[off..end]);
        off = end;
        // Unsigned differences keep non-decreasing gaps exact across the whole int64 range.
        let gap = |a: i64, z: i64| z.wrapping_sub(a) as u64;
        let rounded = time_error > 0.0
            && g.len() >= 3
            && g.windows(2).any(|w| gap(w[0], w[1]) != gap(g[0], g[1]));
        if !rounded {
            if let Some(i) = g.iter().zip(d).position(|(a, z)| a != z) {
                return Err(format!(
                    "block {b}: exact time {} decoded as {} (sample {i})",
                    g[i], d[i]
                ));
            }
            continue;
        }
        let mean = gap(g[0], g[g.len() - 1]) as f64 / (g.len() - 1) as f64;
        let cap = time_error * TIME_SLACK * mean * (1.0 + 1e-12) + 1e-6;
        let mut far = 0usize;
        for i in 0..g.len() {
            let moved = gap(g[i].min(d[i]), g[i].max(d[i])) as f64;
            if moved > cap {
                return Err(format!(
                    "block {b}: time {} moved {moved} ticks to {}, over {TIME_SLACK} x \
                     {time_error} x mean interval {mean}",
                    g[i], d[i]
                ));
            }
            let before = if i > 0 {
                gap(g[i - 1], g[i]) as f64
            } else {
                f64::INFINITY
            };
            let after = if i + 1 < g.len() {
                gap(g[i], g[i + 1]) as f64
            } else {
                f64::INFINITY
            };
            if moved > time_error * before.min(after) {
                far += 1;
            }
        }
        if far > g.len() / 20 {
            return Err(format!(
                "block {b}: {far} of {} times moved more than {time_error} x their own interval",
                g.len()
            ));
        }
    }
    Ok(())
}

/// Encoder knobs that don't affect decoded values, needed to re-encode.
#[derive(Clone)]
pub struct Packing<'a> {
    pub layout: ResidualLayout,
    pub flush: bool,
    pub levels: &'a [i32],
}

fn same_doubles(a: &[f64], b: &[f64]) -> Option<usize> {
    if a.len() != b.len() {
        return Some(a.len().min(b.len()));
    }
    // As `fluxcode.verify`: NaN == NaN and -0.0 == 0.0 (the sign of zero isn't guaranteed).
    a.iter()
        .zip(b)
        .position(|(x, y)| !(x == y || (x.is_nan() && y.is_nan())))
}

/// Known encoder issues that break the fixed point of a plain re-encode for one block, so the
/// property tests and fuzzers keep checking every other block. Each but `EscapeDecision` has a
/// strict-xfail reproduction in `tests/test_fixed_point.py`; remove its arm once the encoder is
/// fixed. (`upsert` holds decisions instead: `tests/test_upsert_hold.py`.)
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KnownFixedPointIssue {
    /// Quantizing adds variance (σ'² ≈ σ² + q²/12): when f·σ sits just under a power of two,
    /// the decoded block's noise-floor step doubles on re-encode.
    NoiseFloorStep,
    /// The escape decision (§5.1.1) flips between the original and the decoded block: e.g. the
    /// first encode escapes finite outliers and quantizes the bulk finely, and the decoded block
    /// doesn't escape them, so its bulk is re-quantized over the full range (or the reverse: a
    /// decoded block whose bulk became constant now escapes a sample, rounding it again). Much
    /// rarer since the exact shortcut replaced the mean trigger (1 in 240,000 property-test
    /// cases, 2026-11-29: the 16-robust-sigma cutoff and the n/16 share remain thresholds); its
    /// old reproduction now passes, and no small new one is pinned yet.
    EscapeDecision,
    /// The decimal or scaled grid differs between the original and the decoded block (kind,
    /// exponent or scale). Grid detection takes evidence from samples the chosen grid then moves: e.g.
    /// `[-2720.25, -0.125, 0, ..]` (rational) fits a scaled grid that rounds -0.125 to 0, and the
    /// decoded `[-2720.244.., 0, ..]` no longer supports it; with an absolute tolerance, a decoded
    /// power-of-two block can be detected as a decimal or scaled grid within the tolerance.
    Grid,
    /// The block's range overflows float64 (`hi - lo > f64::MAX`, the extreme-magnitude path):
    /// e.g. `[-f64::MAX, 8.8e304, 0, ..]` at 3..10 bits decodes its zeros as 1.996e292, and the
    /// decoded block re-encodes on a 2x coarser step.
    ExtremeRange,
}

/// The finite values block `b` stores in the escape trailer (outliers, not NaN/±inf), as bits.
fn finite_escapes(parsed: &ParsedGroup, b: usize) -> Vec<u64> {
    parsed.escaped_values[parsed.escape_offsets[b]..parsed.escape_offsets[b + 1]]
        .iter()
        .filter(|v| v.is_finite())
        .map(|v| v.to_bits())
        .collect()
}

/// A block's grid: its decimal/scaled flags, exponent and (if scaled) `N | D << 16` scale.
type GridKey = (u8, i16, u32);

fn grid_key(parsed: &ParsedGroup, b: usize) -> GridKey {
    let n = parsed.header.num_blocks;
    let kind = parsed.body[b] & (BLOCK_FLAG_DECIMAL | BLOCK_FLAG_SCALED);
    let exponent = get_int16(&parsed.body, grid_exponents_start(n), n, b);
    let scale = if kind & BLOCK_FLAG_SCALED != 0 {
        get_uint32(&parsed.body, grid_scales_start(n), n, b)
    } else {
        0
    };
    (kind, exponent, scale)
}

fn known_issue(
    params: &EncodeParams,
    block: &[f64],
    escapes: (Vec<u64>, Vec<u64>),
    grids: (GridKey, GridKey),
) -> Option<KnownFixedPointIssue> {
    let finite = || block.iter().copied().filter(|v| v.is_finite());
    let (lo, hi) = (
        finite().fold(f64::INFINITY, f64::min),
        finite().fold(f64::NEG_INFINITY, f64::max),
    );
    if params.noise_factor > 0.0 && block.len() >= NOISE_FLOOR_MIN_SAMPLES {
        Some(KnownFixedPointIssue::NoiseFloorStep)
    } else if !escapes.0.is_empty() || !escapes.1.is_empty() {
        // Which samples escape can flip even when the escaped values match.
        Some(KnownFixedPointIssue::EscapeDecision)
    } else if lo <= hi && (hi - lo).is_infinite() {
        Some(KnownFixedPointIssue::ExtremeRange)
    } else if grids.0 != grids.1 && (grids.0 .0 != 0 || grids.1 .0 != 0) {
        Some(KnownFixedPointIssue::Grid)
    } else {
        None
    }
}

/// Checks that an untagged encoded group is a fixed point: re-encoding its decode (times exact)
/// keeps every value, and the third encode's bytes equal the second's. Skipped with a target.
///
/// Blocks that change only through a [`KnownFixedPointIssue`] are tolerated (and returned), and
/// the byte check is then skipped; any other changed block is an error.
pub fn check_fixed_point(
    payload: &[u8],
    params: &EncodeParams,
    packing: &Packing<'_>,
) -> Result<Vec<KnownFixedPointIssue>, String> {
    if params.target_bits != 0.0 {
        return Ok(Vec::new());
    }
    let reencode = |values: &[f64], sizes: &[i64], times: Option<&[i64]>, unit: u8| {
        encode_group(
            values,
            sizes,
            times,
            unit,
            0.0,
            false,
            params,
            packing.layout,
            packing.flush,
            packing.levels,
            None,
        )
        .map_err(|e| format!("fixed_point: re-encode failed: {e}"))
    };
    let parsed = decompress_body(payload).map_err(|e| format!("decode failed: {e}"))?;
    let first = decode_group(payload).map_err(|e| format!("decode failed: {e}"))?;
    let second = reencode(
        &first.values,
        &first.block_sizes,
        first.times.as_deref(),
        first.time_unit,
    )?;
    let second_dec =
        decode_group(&second.payload).map_err(|e| format!("fixed_point: decode failed: {e}"))?;
    let reparsed =
        decompress_body(&second.payload).map_err(|e| format!("fixed_point: decode failed: {e}"))?;
    if second_dec.times != first.times {
        return Err("fixed_point: decoded times changed on exact re-encode".to_string());
    }
    let mut known = Vec::new();
    let mut off = 0usize;
    for (b, &sz) in first.block_sizes.iter().enumerate() {
        let end = off + sz as usize;
        let (was, now) = (&first.values[off..end], &second_dec.values[off..end]);
        off = end;
        let Some(i) = same_doubles(now, was) else {
            continue;
        };
        let escapes = (finite_escapes(&parsed, b), finite_escapes(&reparsed, b));
        let grids = (grid_key(&parsed, b), grid_key(&reparsed, b));
        match known_issue(params, was, escapes, grids) {
            Some(issue) => known.push(issue),
            None => {
                return Err(format!(
                    "fixed_point: block {b} sample {i} changed on re-encode: {:?} -> {:?}",
                    was[i], now[i]
                ))
            }
        }
    }
    if !known.is_empty() {
        return Ok(known);
    }
    let third = reencode(
        &second_dec.values,
        &second_dec.block_sizes,
        second_dec.times.as_deref(),
        second_dec.time_unit,
    )?;
    if third.payload != second.payload {
        return Err("fixed_point: the third encode's bytes differ from the second's".to_string());
    }
    Ok(known)
}

/// Runs every encode guarantee for an untagged group encoded from `samples`/`block_sizes`.
#[allow(clippy::too_many_arguments)]
pub fn check_encode(
    payload: &[u8],
    samples: &[f64],
    block_sizes: &[i64],
    ticks: Option<&[i64]>,
    time_error: f64,
    params: &EncodeParams,
    packing: &Packing<'_>,
) -> Result<(), String> {
    let dec = decode_group(payload).map_err(|e| format!("decode failed: {e}"))?;
    if dec.block_sizes != block_sizes {
        return Err(format!(
            "layout: block sizes {:?}, not {block_sizes:?}",
            dec.block_sizes
        ));
    }
    check_values(samples, &dec.values, block_sizes, &Settings::new(params))?;
    match (ticks, dec.times.as_deref()) {
        (Some(given), Some(got)) => check_times(given, got, block_sizes, time_error)?,
        (None, None) => {}
        _ => return Err("layout: time axis presence changed".to_string()),
    }
    check_fixed_point(payload, params, packing).map(|_| ())
}

/// One series given to a tagged encode.
pub struct SeriesIn<'a> {
    pub tag: &'a str,
    pub samples: &'a [f64],
    pub block_sizes: &'a [i64],
    pub ticks: Option<&'a [i64]>,
}

/// Checks a tagged group: every input series is stored once under its tag, with its own block
/// sizes, values within the bounds and times within `time_error` (series may be reordered).
pub fn check_tagged(
    payload: &[u8],
    series: &[SeriesIn<'_>],
    time_error: f64,
    params: &EncodeParams,
) -> Result<(), String> {
    let dec = decode_group(payload).map_err(|e| format!("decode failed: {e}"))?;
    let table = dec
        .series
        .as_ref()
        .ok_or("layout: tagged group decoded without a series table")?;
    if table.tags.len() != series.len() {
        return Err(format!(
            "layout: {} series stored, {} given",
            table.tags.len(),
            series.len()
        ));
    }
    let (mut block, mut sample) = (0usize, 0usize);
    for (tag, &count) in table.tags.iter().zip(&table.block_counts) {
        let s = series
            .iter()
            .find(|s| s.tag == tag)
            .ok_or_else(|| format!("layout: stored tag {tag:?} wasn't given"))?;
        let sizes = &dec.block_sizes[block..block + count];
        if sizes != s.block_sizes {
            return Err(format!(
                "series {tag:?}: block sizes {sizes:?}, not {:?}",
                s.block_sizes
            ));
        }
        let n = s.samples.len();
        let got = &dec.values[sample..sample + n];
        check_values(s.samples, got, sizes, &Settings::new(params))
            .map_err(|e| format!("series {tag:?}: {e}"))?;
        match (s.ticks, dec.times.as_deref()) {
            (Some(given), Some(all)) => {
                check_times(given, &all[sample..sample + n], sizes, time_error)
                    .map_err(|e| format!("series {tag:?}: {e}"))?;
            }
            (None, None) => {}
            _ => return Err("layout: time axis presence changed".to_string()),
        }
        block += count;
        sample += n;
    }
    if block != dec.block_sizes.len() || sample != dec.values.len() {
        return Err("layout: series table doesn't cover the group".to_string());
    }
    Ok(())
}

/// What `upsert` must produce, computed naively from the old group's decode: drop old samples
/// in a delete range or sharing a timestamp with a new one, then merge the new samples in,
/// stably by time (new samples with equal timestamps keep their order).
pub fn upsert_model(
    old_ticks: &[i64],
    old_values: &[f64],
    ticks: &[i64],
    samples: &[f64],
    delete_ranges: &[(i64, i64)],
) -> (Vec<i64>, Vec<f64>) {
    let mut merged: Vec<(i64, f64)> = old_ticks
        .iter()
        .zip(old_values)
        .filter(|(t, _)| {
            !delete_ranges.iter().any(|&(a, z)| a <= **t && **t < z)
                && ticks.binary_search(t).is_err()
        })
        .map(|(&t, &v)| (t, v))
        .chain(ticks.iter().copied().zip(samples.iter().copied()))
        .collect();
    merged.sort_by_key(|&(t, _)| t); // stable
    merged.into_iter().unzip()
}

/// Checks an `upsert` result against [`upsert_model`]: every surviving and new sample is
/// present with its exact time, values within the bounds of the block they landed in, each
/// carried-over block (not in `indices`) identical to an old block, and the returned statistics
/// those of the re-encoded blocks.
#[allow(clippy::too_many_arguments)]
pub fn check_upsert(
    old_payload: &[u8],
    ticks: &[i64],
    samples: &[f64],
    delete_ranges: &[(i64, i64)],
    params: &EncodeParams,
    result_payload: &[u8],
    indices: &[i64],
    block_min: &[f64],
    block_max: &[f64],
) -> Result<(), String> {
    let old = decode_group(old_payload).map_err(|e| format!("old decode failed: {e}"))?;
    let new = decode_group(result_payload).map_err(|e| format!("upsert decode failed: {e}"))?;
    let old_ticks = old.times.as_deref().ok_or("old group has no times")?;
    let new_ticks = new
        .times
        .as_deref()
        .ok_or("upserted group lost its times")?;
    let (want_ticks, want_values) =
        upsert_model(old_ticks, &old.values, ticks, samples, delete_ranges);
    if new_ticks != want_ticks.as_slice() {
        let i = new_ticks
            .iter()
            .zip(&want_ticks)
            .position(|(a, b)| a != b)
            .unwrap_or(new_ticks.len().min(want_ticks.len()));
        return Err(format!(
            "upsert: times differ from the model at sample {i} ({} vs {} samples): got {:?}, \
             want {:?}",
            new_ticks.len(),
            want_ticks.len(),
            new_ticks.get(i),
            want_ticks.get(i)
        ));
    }
    // New samples sharing a timestamp keep their order, so values line up one to one.
    check_values(
        &want_values,
        &new.values,
        &new.block_sizes,
        &Settings::new(params),
    )
    .map_err(|e| format!("upsert: {e}"))?;

    let blocks = |sizes: &[i64]| {
        let mut off = 0usize;
        sizes
            .iter()
            .map(|&s| {
                let r = off..off + s as usize;
                off += s as usize;
                r
            })
            .collect::<Vec<_>>()
    };
    let (old_blocks, new_blocks) = (blocks(&old.block_sizes), blocks(&new.block_sizes));
    if indices.windows(2).any(|w| w[0] >= w[1])
        || indices
            .iter()
            .any(|&i| i < 0 || i as usize >= new_blocks.len())
    {
        return Err(format!(
            "upsert: indices {indices:?} not increasing block indices"
        ));
    }
    if block_min.len() != indices.len() || block_max.len() != indices.len() {
        return Err("upsert: statistics don't match indices".to_string());
    }
    for (b, r) in new_blocks.iter().enumerate() {
        match indices.binary_search(&(b as i64)) {
            Ok(k) => {
                let finite: Vec<f64> = want_values[r.clone()]
                    .iter()
                    .copied()
                    .filter(|v| v.is_finite())
                    .collect();
                let lo = finite.iter().copied().fold(f64::NAN, f64::min);
                let hi = finite.iter().copied().fold(f64::NAN, f64::max);
                let same = |a: f64, z: f64| a == z || (a.is_nan() && z.is_nan());
                if !same(block_min[k], lo) || !same(block_max[k], hi) {
                    return Err(format!(
                        "upsert: block {b} min/max ({}, {}), not ({lo}, {hi})",
                        block_min[k], block_max[k]
                    ));
                }
            }
            Err(_) => {
                let (t, v) = (&new_ticks[r.clone()], &new.values[r.clone()]);
                let carried = old_blocks.iter().any(|o| {
                    old_ticks[o.clone()] == *t && same_doubles(&old.values[o.clone()], v).is_none()
                });
                if !r.is_empty() && !carried {
                    return Err(format!(
                        "upsert: block {b} isn't in indices but matches no old block"
                    ));
                }
            }
        }
    }
    Ok(())
}
