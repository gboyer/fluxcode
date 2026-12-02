// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Garry Boyer
//! Comprehensive pure-Rust regression, randomized round-trip, splice/update, and mutation fuzzing
//! test suite for `signewton_codec`.
//!
//! Zero external dependencies beyond `std` and `zstd_safe`. Scales via environment variables:
//! - `SIGNEWTON_FUZZ_ITERS` (default `200`): number of randomized iterations per property/fuzz test.
//! - `SIGNEWTON_FUZZ_SEED` (default `20261127`): base seed for deterministic PRNG streams.

use std::env;

#[path = "common/guarantees.rs"]
mod guarantees;

use signewton_codec::compress::ResidualLayout;
use signewton_codec::decoder::{decode_group, DecodeError};
use signewton_codec::encoder::EncodeParams;
use signewton_codec::format::{
    TimeUnitCode, GROUP_FLAG_SERIES, HEADER_BYTES, MAX_BLOCK_LEN, SERIES_HEADER_BYTES,
};
use signewton_codec::grids::{
    tolerance_exponent, tolerance_step, GRIDS_BINARY, GRIDS_DECIMAL, GRIDS_RATIONAL, NO_FLOOR_EXP,
};
use signewton_codec::group::{
    encode_group, encode_tagged_group, update_group, upsert_group, BlockSizing, SeriesOrder,
    TaggedSeries,
};

/// Deterministic SplitMix64 PRNG for zero-dependency property testing and fuzzing.
#[derive(Clone)]
struct SplitMix64(u64);

impl SplitMix64 {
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

    fn next_f64(&mut self) -> f64 {
        // Uniform in [0.0, 1.0).
        ((self.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
    }

    fn next_signed_f64(&mut self) -> f64 {
        self.next_f64() * 2.0 - 1.0
    }

    fn range_usize(&mut self, lo: usize, hi_exclusive: usize) -> usize {
        debug_assert!(lo < hi_exclusive);
        lo + (self.next_u64() as usize) % (hi_exclusive - lo)
    }

    fn range_i64(&mut self, lo: i64, hi_inclusive: i64) -> i64 {
        debug_assert!(lo <= hi_inclusive);
        let span = (hi_inclusive as i128 - lo as i128 + 1) as u128;
        let offset = (self.next_u64() as u128) % span;
        (lo as i128 + offset as i128) as i64
    }

    fn bool(&mut self, numerator: u64, denominator: u64) -> bool {
        (self.next_u64() % denominator) < numerator
    }

    fn choose<'a, T>(&mut self, items: &'a [T]) -> &'a T {
        &items[self.range_usize(0, items.len())]
    }
}

fn fuzz_iters() -> usize {
    env::var("SIGNEWTON_FUZZ_ITERS")
        .ok()
        .and_then(|s| s.parse::<usize>().ok())
        .filter(|&n| n > 0)
        .unwrap_or(200)
}

fn fuzz_seed() -> u64 {
    env::var("SIGNEWTON_FUZZ_SEED")
        .ok()
        .and_then(|s| s.parse::<u64>().ok())
        .unwrap_or(2026_1127)
}

fn default_params() -> EncodeParams {
    EncodeParams {
        min_bits: 1,
        max_bits: 16,
        orders_mask: 0x0F,
        noise_factor: 0.0,
        target_bits: 0.0,
        grids: GRIDS_RATIONAL,
        tolerance_exp: NO_FLOOR_EXP,
        tol_step: 0.0,
    }
}

/// Computes `(min, max, mean, max_abs, count)` over finite samples in `block` without overflowing
/// near `±f64::MAX`.
fn finite_block_stats(block: &[f64]) -> (f64, f64, f64, f64, usize) {
    let mut min_v = f64::INFINITY;
    let mut max_v = f64::NEG_INFINITY;
    let mut count = 0usize;
    for &x in block {
        if x.is_finite() {
            if x < min_v {
                min_v = x;
            }
            if x > max_v {
                max_v = x;
            }
            count += 1;
        }
    }
    if count == 0 {
        return (f64::NAN, f64::NAN, f64::NAN, 0.0, 0);
    }
    let max_abs = min_v.abs().max(max_v.abs());
    if count == 1 {
        return (min_v, max_v, min_v, max_abs, 1);
    }
    // Shift by midpoint and divide each term by `count` before summing so even
    // many ±DBL_MAX values never overflow intermediate sums.
    let mid = min_v * 0.5 + max_v * 0.5;
    let inv_n = 1.0 / (count as f64);
    let mut sum = 0.0f64;
    let mut comp = 0.0f64;
    for &x in block {
        if x.is_finite() {
            let y = (x - mid) * inv_n - comp;
            let t = sum + y;
            comp = (t - sum) - y;
            sum = t;
        }
    }
    let mean = mid + sum;
    (min_v, max_v, mean, max_abs, count)
}

fn assert_values_bit_identical(a: &[f64], b: &[f64], ctx: &str) {
    assert_eq!(a.len(), b.len(), "{ctx}: length mismatch");
    for (idx, (&va, &vb)) in a.iter().zip(b.iter()).enumerate() {
        if va.is_nan() && vb.is_nan() {
            continue;
        }
        assert_eq!(
            va.to_bits(),
            vb.to_bits(),
            "{ctx}: sample {idx} mismatch: {va:?} vs {vb:?}"
        );
    }
}

fn payload_header_len(payload: &[u8]) -> Option<usize> {
    if payload.len() < HEADER_BYTES {
        return None;
    }
    let hdr_len = if (payload[1] & GROUP_FLAG_SERIES) != 0 {
        HEADER_BYTES + SERIES_HEADER_BYTES
    } else {
        HEADER_BYTES
    };
    (payload.len() >= hdr_len).then_some(hdr_len)
}

fn raw_zstd_decompress(payload: &[u8]) -> Option<Vec<u8>> {
    let hdr_len = payload_header_len(payload)?;
    if payload.len() <= hdr_len {
        return None;
    }
    let frame = &payload[hdr_len..];
    let size = zstd_safe::get_frame_content_size(frame).ok()?? as usize;
    let mut out = vec![0u8; size];
    let n = zstd_safe::decompress(&mut out, frame).ok()?;
    out.truncate(n);
    Some(out)
}

fn raw_zstd_recompress(header: &[u8], body: &[u8]) -> Vec<u8> {
    let mut compressed = vec![0u8; zstd_safe::compress_bound(body.len())];
    let n = zstd_safe::compress(&mut compressed, body, 1).expect("zstd compress failed");
    compressed.truncate(n);
    let mut out = Vec::with_capacity(header.len() + compressed.len());
    out.extend_from_slice(header);
    out.extend_from_slice(&compressed);
    out
}

/// Generates a diverse block of `len` samples, returning `(samples, is_clean_grid)`.
fn gen_block(rng: &mut SplitMix64, len: usize) -> (Vec<f64>, bool) {
    if len == 0 {
        return (Vec::new(), false);
    }
    let kind = rng.range_usize(0, 14);
    match kind {
        0 => {
            // Constant finite value (including 0.0, -0.0, subnormals, DBL_MAX).
            let choices = [
                0.0,
                -0.0,
                1.0,
                -42.5,
                5e-324,
                1e-310,
                f64::MAX,
                -f64::MAX,
                rng.next_signed_f64() * 1e6,
            ];
            let v = *rng.choose(&choices);
            (vec![v; len], false)
        }
        1 => {
            // Linear ramp.
            let base = rng.next_signed_f64() * 1e3;
            let slope = rng.next_signed_f64() * 10.0;
            let vals = (0..len).map(|i| base + slope * (i as f64)).collect();
            (vals, false)
        }
        2 => {
            // Noisy sine wave.
            let amp = 10.0f64.powf(rng.next_signed_f64() * 4.0);
            let freq = 0.01 + rng.next_f64() * 0.3;
            let noise = amp * 0.005 * rng.next_f64();
            let vals = (0..len)
                .map(|i| amp * (i as f64 * freq).sin() + noise * rng.next_signed_f64())
                .collect();
            (vals, false)
        }
        3 => {
            // Random walk.
            let mut acc = rng.next_signed_f64() * 100.0;
            let step = 0.1 + rng.next_f64() * 5.0;
            let mut vals = Vec::with_capacity(len);
            for _ in 0..len {
                acc += step * rng.next_signed_f64();
                vals.push(acc);
            }
            (vals, false)
        }
        4 => {
            // Clean decimal grid: 0.1, 0.01, or 0.001, spanning < 10_000 steps.
            let div = *rng.choose(&[10.0, 100.0, 1000.0]);
            let base = rng.range_i64(-50_000, 50_000);
            let mut cur = base;
            let mut vals = Vec::with_capacity(len);
            for _ in 0..len {
                cur += rng.range_i64(-15, 15);
                cur = cur.clamp(base - 4_000, base + 4_000);
                vals.push((cur as f64) / div);
            }
            (vals, true)
        }
        5 => {
            // Clean rational grid: 0.05, 1/3, or 10/4095, spanning < 10_000 steps.
            let mode = rng.range_usize(0, 3);
            let base = rng.range_i64(-10_000, 10_000);
            let mut cur = base;
            let mut vals = Vec::with_capacity(len);
            for _ in 0..len {
                cur += rng.range_i64(-10, 10);
                cur = cur.clamp(base - 3_000, base + 3_000);
                let v = match mode {
                    0 => (cur as f64) * 5.0 / 100.0,
                    1 => (cur as f64) / 3.0,
                    _ => (cur as f64) * 10.0 / 4095.0,
                };
                vals.push(v);
            }
            // Only 0.05 (a decimal grid) is exact at any length. The rational search skips
            // blocks of up to 8 samples (ENCODER.md §5.4), and 10 / 4095 is within 2.4e-9 of
            // 0.002442, so a block spanning a few dozen steps can take the 10^-6 decimal grid
            // within its detection tolerance instead (lossy, inside the bound checked below).
            (vals, mode == 0 || (mode == 1 && len > 8))
        }
        6 => {
            // Float32-rounded decimal walk.
            let base = rng.range_i64(-10_000, 10_000);
            let mut cur = base;
            let mut vals = Vec::with_capacity(len);
            for _ in 0..len {
                cur += rng.range_i64(-20, 20);
                vals.push(((cur as f64) / 100.0) as f32 as f64);
            }
            (vals, false)
        }
        7 => {
            // Mix with NaN, +Inf, -Inf, and outliers.
            let mut vals = Vec::with_capacity(len);
            for i in 0..len {
                let r = rng.range_usize(0, 20);
                let v = match r {
                    0 => f64::NAN,
                    1 => f64::INFINITY,
                    2 => f64::NEG_INFINITY,
                    3 => *rng.choose(&[-9999.0, 1e6, -1e9]),
                    _ => 5.0 + 0.5 * ((i as f64) * 0.05).sin(),
                };
                vals.push(v);
            }
            (vals, false)
        }
        8 => {
            // All non-finite (NaN / +Inf / -Inf).
            let special = [f64::NAN, f64::INFINITY, f64::NEG_INFINITY];
            let vals = (0..len).map(|_| *rng.choose(&special)).collect();
            (vals, false)
        }
        9 => {
            // Subnormals and near-zero values.
            let vals = (0..len)
                .map(|_| {
                    if rng.bool(1, 5) {
                        *rng.choose(&[0.0, -0.0, 5e-324, -5e-324, f64::MIN_POSITIVE])
                    } else {
                        rng.next_signed_f64() * 1e-310
                    }
                })
                .collect();
            (vals, false)
        }
        10 => {
            // Extreme magnitudes near ±DBL_MAX paired with 0.0 / small values.
            let pool = [
                f64::MAX,
                -f64::MAX,
                f64::MAX * 0.5,
                -f64::MAX * 0.5,
                0.0,
                -0.0,
                1.0,
                5e-324,
            ];
            let vals = (0..len)
                .map(|_| {
                    if rng.bool(1, 2) {
                        *rng.choose(&pool)
                    } else {
                        rng.next_signed_f64() * f64::MAX
                    }
                })
                .collect();
            (vals, false)
        }
        11 => {
            // Outlier-heavy signal (smooth baseline with repeated sentinel spikes).
            let mut vals = Vec::with_capacity(len);
            for i in 0..len {
                if rng.bool(1, 25) {
                    vals.push(-9999.0);
                } else if rng.bool(1, 40) {
                    vals.push(1e7);
                } else {
                    vals.push(10.0 + ((i as f64) * 0.02).cos() + rng.next_signed_f64() * 0.002);
                }
            }
            (vals, false)
        }
        12 => {
            // Power-of-two exact grid.
            let exp = rng.range_i64(-10, 10) as i32;
            let step = 2.0f64.powi(exp);
            let mut cur = rng.range_i64(-1000, 1000);
            let mut vals = Vec::with_capacity(len);
            for _ in 0..len {
                cur += rng.range_i64(-5, 5);
                vals.push((cur as f64) * step);
            }
            (vals, false)
        }
        _ => {
            // White noise at random scale.
            let scale = 10.0f64.powf(rng.next_signed_f64() * 20.0);
            let vals = (0..len).map(|_| rng.next_signed_f64() * scale).collect();
            (vals, false)
        }
    }
}

fn gen_params(rng: &mut SplitMix64) -> (EncodeParams, ResidualLayout, bool, Vec<i32>) {
    let min_bits = rng.range_usize(1, 17) as u8;
    let max_bits = rng.range_usize(min_bits as usize, 17) as u8;
    let orders_mask = rng.range_usize(1, 16) as u8;
    let noise_factor = if rng.bool(1, 2) {
        0.0
    } else {
        *rng.choose(&[0.25, 0.5, 1.0, 2.0])
    };
    let target_bits = if rng.bool(2, 3) {
        0.0
    } else {
        *rng.choose(&[4.0, 6.0, 8.0, 12.0])
    };
    let grids = *rng.choose(&[GRIDS_BINARY, GRIDS_DECIMAL, GRIDS_RATIONAL]);
    let abs_tol = if rng.bool(3, 4) {
        0.0
    } else {
        *rng.choose(&[1e-4, 0.01, 0.05, 0.5, 10.0])
    };
    let params = EncodeParams {
        min_bits,
        max_bits,
        orders_mask,
        noise_factor,
        target_bits,
        grids,
        tolerance_exp: tolerance_exponent(abs_tol),
        tol_step: tolerance_step(abs_tol),
    };
    let layout = match rng.range_usize(0, 4) {
        0 => ResidualLayout::Heuristic,
        1 => ResidualLayout::Best,
        2 => ResidualLayout::PerSeries,
        _ => ResidualLayout::BestPerSeries,
    };
    let flush = rng.bool(1, 2);
    let levels: Vec<i32> = match rng.range_usize(0, 4) {
        0 => vec![1],
        1 => vec![3],
        2 => vec![5],
        _ => vec![1, 5],
    };
    (params, layout, flush, levels)
}

fn gen_ticks(rng: &mut SplitMix64, total_samples: usize) -> (Vec<i64>, u8, f64) {
    let unit = *rng.choose(&[
        TimeUnitCode::Seconds as u8,
        TimeUnitCode::Milliseconds as u8,
        TimeUnitCode::Microseconds as u8,
        TimeUnitCode::Nanoseconds as u8,
    ]);
    let time_error = if rng.bool(2, 3) {
        0.0
    } else {
        *rng.choose(&[0.01, 0.05, 0.1, 0.25, 0.5])
    };
    if total_samples == 0 {
        return (Vec::new(), unit, time_error);
    }
    let start = rng.range_i64(-1_000_000_000, 1_790_000_000_000_000);
    let mode = rng.range_usize(0, 5);
    let mut ticks = Vec::with_capacity(total_samples);
    let mut cur = start;
    match mode {
        0 => {
            // Regular spacing.
            let step = rng.range_i64(1, 10_000);
            for i in 0..total_samples {
                ticks.push(start + (i as i64) * step);
            }
        }
        1 => {
            // Constant timestamps (zero deltas).
            ticks.resize(total_samples, start);
        }
        2 => {
            // Jittered regular clock.
            let step = rng.range_i64(100, 20_000);
            let jitter = (step / 20).max(1);
            for i in 0..total_samples {
                let raw = start + (i as i64) * step + rng.range_i64(-jitter, jitter);
                cur = if i == 0 { raw } else { cur.max(raw) };
                ticks.push(cur);
            }
        }
        3 => {
            // Irregular with occasional large gaps.
            for i in 0..total_samples {
                if i > 0 {
                    let delta = if rng.bool(1, 20) {
                        rng.range_i64(100_000, 10_000_000)
                    } else {
                        rng.range_i64(0, 5_000)
                    };
                    cur = cur.saturating_add(delta);
                }
                ticks.push(cur);
            }
        }
        _ => {
            // Wide gaps (> 2^32 ticks) exercising 64-bit wide time planes.
            for i in 0..total_samples {
                if i > 0 {
                    let delta = if rng.bool(1, 10) {
                        rng.range_i64(1i64 << 32, 1i64 << 36)
                    } else {
                        rng.range_i64(1, 1_000)
                    };
                    cur = cur.saturating_add(delta);
                }
                ticks.push(cur);
            }
        }
    }
    (ticks, unit, time_error)
}

// ======================================================================================
// a. Regression tests
// ======================================================================================

#[test]
fn regression_dbl_max_pairs() {
    let pairs = [
        (f64::MAX, 0.0),
        (f64::MAX, -0.0),
        (f64::MAX, 5e-324),
        (f64::MAX, 1.0),
        (f64::MAX, -f64::MAX),
        (-f64::MAX, 0.0),
        (-f64::MAX, -0.0),
        (-f64::MAX, 5e-324),
        (-f64::MAX, 1.0),
    ];
    for &(a, b) in &pairs {
        for samples in [vec![a, b], vec![b, a], vec![a, b, a, b, a, b, a, b, a, b]] {
            for grids in [GRIDS_BINARY, GRIDS_DECIMAL, GRIDS_RATIONAL] {
                for noise_factor in [0.0, 0.5] {
                    let params = EncodeParams {
                        grids,
                        noise_factor,
                        ..default_params()
                    };
                    let enc = encode_group(
                        &samples,
                        &[samples.len() as i64],
                        None,
                        0,
                        0.0,
                        true,
                        &params,
                        ResidualLayout::Best,
                        true,
                        &[5],
                        None,
                    )
                    .unwrap_or_else(|e| {
                        panic!("encode failed for pair ({a:?}, {b:?}) grids={grids}: {e}")
                    });
                    let dec = decode_group(&enc.payload).unwrap_or_else(|e| {
                        panic!("decode failed for pair ({a:?}, {b:?}) grids={grids}: {e}")
                    });
                    assert_eq!(dec.values.len(), samples.len());
                    let half_span = (0.5 * a.max(b)) - (0.5 * a.min(b));
                    let half_bound =
                        half_span * 2.0f64.powi(-(params.min_bits as i32)) * (1.0 + 1e-12)
                            + 2.0 * f64::MIN_POSITIVE;
                    for (&orig, &got) in samples.iter().zip(dec.values.iter()) {
                        assert!(
                            got.is_finite(),
                            "decoded non-finite value for pair ({a:?}, {b:?}): {:?}",
                            dec.values
                        );
                        if noise_factor == 0.0 {
                            let half_err = (0.5 * got - 0.5 * orig).abs();
                            assert!(
                                half_err <= half_bound,
                                "pair ({a:?}, {b:?}) grids={grids}: err {} exceeds bound {}",
                                2.0 * half_err,
                                2.0 * half_bound
                            );
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn regression_constant_65535_effort5() {
    let samples = vec![42.125f64; MAX_BLOCK_LEN];
    let params = default_params();
    let enc = encode_group(
        &samples,
        &[MAX_BLOCK_LEN as i64],
        None,
        0,
        0.0,
        true,
        &params,
        ResidualLayout::Best,
        true,
        &[5],
        None,
    )
    .expect("encode constant 65535 failed");
    let dec = decode_group(&enc.payload).expect("decode constant 65535 failed");
    assert_eq!(dec.block_sizes, vec![MAX_BLOCK_LEN as i64]);
    assert_eq!(dec.values.len(), MAX_BLOCK_LEN);
    assert!(dec.values.iter().all(|&v| v == 42.125));
}

#[test]
fn regression_corrupt_empty_zstd_frame() {
    // Valid 8-byte header for 0 blocks / 0 samples followed by corrupt zstd bytes.
    let mut corrupt_empty = vec![1u8, 0, 0, 0, 0, 0, 0, 0];
    corrupt_empty.extend_from_slice(&[0xFF, 0xFE, 0xFD, 0xFC, 0x00, 0x01, 0x02, 0x03]);
    assert!(
        matches!(decode_group(&corrupt_empty), Err(DecodeError::Zstd(_))),
        "expected DecodeError::Zstd for corrupt empty frame"
    );

    // Also verify a valid header with an empty zstd frame (0 bytes after header) fails with Zstd.
    let truncated_empty = vec![1u8, 0, 0, 0, 0, 0, 0, 0];
    assert!(
        matches!(decode_group(&truncated_empty), Err(DecodeError::Zstd(_))),
        "expected DecodeError::Zstd for empty zstd payload"
    );
}

// ======================================================================================
// b. Randomized round-trip property tests
// ======================================================================================

#[test]
fn prop_encode_decode_roundtrip() {
    let iters = fuzz_iters();
    let mut rng = SplitMix64::new(fuzz_seed() ^ 0x1111_2222_3333_4444);

    for iter in 0..iters {
        let num_blocks = rng.range_usize(0, 10);
        let mut block_sizes = Vec::with_capacity(num_blocks);
        let mut samples = Vec::new();
        let mut clean_flags = Vec::with_capacity(num_blocks);

        for _ in 0..num_blocks {
            let len = match rng.range_usize(0, 5) {
                0 => 0,
                1 => rng.range_usize(1, 9),
                2 => rng.range_usize(9, 40),
                3 => rng.range_usize(40, 260),
                _ => rng.range_usize(260, 600),
            };
            let (blk, is_clean) = gen_block(&mut rng, len);
            block_sizes.push(len as i64);
            samples.extend_from_slice(&blk);
            clean_flags.push(is_clean);
        }

        let (params, layout, flush, levels) = gen_params(&mut rng);
        let timed = rng.bool(1, 2);
        let (ticks_vec, time_unit, time_error) = if timed {
            gen_ticks(&mut rng, samples.len())
        } else {
            (Vec::new(), 0, 0.0)
        };
        let ticks_opt = if timed {
            Some(ticks_vec.as_slice())
        } else {
            None
        };

        let enc = encode_group(
            &samples,
            &block_sizes,
            ticks_opt,
            time_unit,
            time_error,
            true,
            &params,
            layout,
            flush,
            &levels,
            None,
        )
        .unwrap_or_else(|e| panic!("iter {iter}: encode_group failed: {e}"));

        let dec = decode_group(&enc.payload)
            .unwrap_or_else(|e| panic!("iter {iter}: decode_group failed: {e}"));

        // Every documented guarantee (range/fine bounds whatever the noise floor, target or
        // tolerance do; time displacement caps; fixed point), as `signewton.codec.verify` checks them.
        let packing = guarantees::Packing {
            layout,
            flush,
            levels: &levels,
        };
        guarantees::check_encode(
            &enc.payload,
            &samples,
            &block_sizes,
            ticks_opt,
            time_error,
            &params,
            &packing,
        )
        .unwrap_or_else(|e| panic!("iter {iter}: {e}"));

        assert_eq!(
            dec.block_sizes, block_sizes,
            "iter {iter}: block_sizes mismatch"
        );
        assert_eq!(
            dec.values.len(),
            samples.len(),
            "iter {iter}: sample count mismatch"
        );
        assert_eq!(dec.time_unit, time_unit, "iter {iter}: time_unit mismatch");

        // Verify per-block values, non-finite preservation, and summary stats.
        let mut offset = 0usize;
        for (b, &sz_i64) in block_sizes.iter().enumerate() {
            let sz = sz_i64 as usize;
            let orig_blk = &samples[offset..offset + sz];
            let dec_blk = &dec.values[offset..offset + sz];
            offset += sz;

            let (min_v, max_v, mean_v, max_abs, finite_count) = finite_block_stats(orig_blk);
            if finite_count == 0 {
                assert!(
                    enc.block_min[b].is_nan(),
                    "iter {iter} blk {b}: min should be NaN"
                );
                assert!(
                    enc.block_max[b].is_nan(),
                    "iter {iter} blk {b}: max should be NaN"
                );
                assert!(
                    enc.block_mean[b].is_nan(),
                    "iter {iter} blk {b}: mean should be NaN"
                );
            } else {
                assert_eq!(
                    enc.block_min[b], min_v,
                    "iter {iter} blk {b}: block_min mismatch"
                );
                assert_eq!(
                    enc.block_max[b], max_v,
                    "iter {iter} blk {b}: block_max mismatch"
                );
                let mean_tol = 1e-11 * max_abs + 1e-300;
                assert!(
                    (enc.block_mean[b] - mean_v).abs() <= mean_tol,
                    "iter {iter} blk {b}: block_mean {} vs expected {} (tol {mean_tol})",
                    enc.block_mean[b],
                    mean_v
                );
            }

            let lossless_clean = clean_flags[b]
                && params.noise_factor == 0.0
                && params.target_bits == 0.0
                && params.tol_step == 0.0
                && params.max_bits == 16
                && params.grids == GRIDS_RATIONAL;
            // With noise floor, target, and absolute tolerance all off, every finite sample must
            // satisfy `|got - orig| <= range * 2^-min_bits` (evaluated at half scale near DBL_MAX).
            let check_min_bits_bound = finite_count > 0
                && params.noise_factor == 0.0
                && params.target_bits == 0.0
                && params.tol_step == 0.0;
            let half_span = 0.5 * max_v - 0.5 * min_v;
            let half_bound = half_span * 2.0f64.powi(-(params.min_bits as i32)) * (1.0 + 1e-12)
                + 2.0 * f64::MIN_POSITIVE;

            for (i, (&orig, &got)) in orig_blk.iter().zip(dec_blk.iter()).enumerate() {
                if orig.is_nan() {
                    assert!(
                        got.is_nan(),
                        "iter {iter} blk {b} [{i}]: expected NaN, got {got}"
                    );
                } else if orig.is_infinite() {
                    assert_eq!(
                        got.to_bits(),
                        orig.to_bits(),
                        "iter {iter} blk {b} [{i}]: expected {orig}, got {got}"
                    );
                } else {
                    assert!(
                        got.is_finite(),
                        "iter {iter} blk {b} [{i}]: finite {orig} decoded as non-finite {got}"
                    );
                    if lossless_clean {
                        assert_eq!(
                            got, orig,
                            "iter {iter} blk {b} [{i}]: clean grid not lossless: {got} vs {orig}"
                        );
                    } else if check_min_bits_bound {
                        let half_err = (0.5 * got - 0.5 * orig).abs();
                        assert!(
                            half_err <= half_bound,
                            "iter {iter} blk {b} [{i}]: err {} exceeds range*2^-{} ({})",
                            2.0 * half_err,
                            params.min_bits,
                            2.0 * half_bound
                        );
                    }
                }
            }
        }

        // Verify timestamps.
        if timed {
            let dec_times = dec.times.expect("iter: timed group missing times");
            assert_eq!(dec_times.len(), ticks_vec.len());
            if time_error == 0.0 {
                assert_eq!(dec_times, ticks_vec, "iter {iter}: exact times mismatch");
            } else {
                for i in 1..dec_times.len() {
                    assert!(
                        dec_times[i] >= dec_times[i - 1],
                        "iter {iter}: rounded times decreased at {i}"
                    );
                }
            }
        } else {
            assert!(dec.times.is_none());
        }
    }
}

// ======================================================================================
// c. Randomized splice / update property tests
// ======================================================================================

#[test]
fn prop_update_preserves_untouched_blocks() {
    let iters = (fuzz_iters() / 2).max(50);
    let mut rng = SplitMix64::new(fuzz_seed() ^ 0x5555_6666_7777_8888);

    for iter in 0..iters {
        let mode = iter % 4;
        let (params, layout, flush, levels) = gen_params(&mut rng);

        match mode {
            0 | 1 => {
                // Untimed (0) or timed (1) `update_group`.
                let timed = mode == 1;
                let num_blocks = rng.range_usize(2, 8);
                let mut sizes = Vec::with_capacity(num_blocks);
                let mut samples = Vec::new();
                for _ in 0..num_blocks {
                    let len = rng.range_usize(0, 120);
                    let (blk, _) = gen_block(&mut rng, len);
                    sizes.push(len as i64);
                    samples.extend_from_slice(&blk);
                }
                let (ticks, unit, te) = if timed {
                    // Use regular increasing ticks so we can splice a contiguous subrange cleanly.
                    let step = rng.range_i64(10, 1000);
                    let t: Vec<i64> = (0..samples.len())
                        .map(|i| 1_000_000 + (i as i64) * step)
                        .collect();
                    (
                        t,
                        TimeUnitCode::Microseconds as u8,
                        if rng.bool(1, 2) { 0.0 } else { 0.05 },
                    )
                } else {
                    (Vec::new(), 0, 0.0)
                };

                let enc = encode_group(
                    &samples,
                    &sizes,
                    if timed { Some(ticks.as_slice()) } else { None },
                    unit,
                    te,
                    true,
                    &params,
                    layout,
                    flush,
                    &levels,
                    None,
                )
                .unwrap_or_else(|e| panic!("iter {iter}: initial encode_group failed: {e}"));
                let before = decode_group(&enc.payload).expect("decode before failed");

                // Replace 1 existing block (and optionally append 1 new block after a gap).
                let target = rng.range_usize(0, num_blocks);
                let mut upd_indices = vec![target as i64];
                let mut upd_sizes = Vec::new();
                let mut upd_samples = Vec::new();
                let mut upd_ticks = Vec::new();

                let mut offsets = vec![0usize; num_blocks + 1];
                for b in 0..num_blocks {
                    offsets[b + 1] = offsets[b] + sizes[b] as usize;
                }

                if timed {
                    // Keep target block's timestamp range inside its neighbours.
                    let orig_len = sizes[target] as usize;
                    let (new_blk, _) = gen_block(&mut rng, orig_len);
                    upd_sizes.push(orig_len as i64);
                    upd_samples.extend_from_slice(&new_blk);
                    if let Some(ref bt) = before.times {
                        upd_ticks.extend_from_slice(&bt[offsets[target]..offsets[target + 1]]);
                    }
                    if rng.bool(1, 2) {
                        let append_idx = num_blocks + rng.range_usize(0, 2);
                        let append_len = rng.range_usize(1, 40);
                        let (app_blk, _) = gen_block(&mut rng, append_len);
                        let last_t = before
                            .times
                            .as_ref()
                            .and_then(|t| t.last().copied())
                            .unwrap_or(1_000_000);
                        upd_indices.push(append_idx as i64);
                        upd_sizes.push(append_len as i64);
                        upd_samples.extend_from_slice(&app_blk);
                        for k in 0..append_len {
                            upd_ticks.push(last_t + 10_000 + (k as i64) * 50);
                        }
                    }
                } else {
                    let new_len = rng.range_usize(0, 80);
                    let (new_blk, _) = gen_block(&mut rng, new_len);
                    upd_sizes.push(new_len as i64);
                    upd_samples.extend_from_slice(&new_blk);
                    if rng.bool(1, 2) {
                        let append_idx = num_blocks + rng.range_usize(0, 3);
                        let append_len = rng.range_usize(1, 50);
                        let (app_blk, _) = gen_block(&mut rng, append_len);
                        upd_indices.push(append_idx as i64);
                        upd_sizes.push(append_len as i64);
                        upd_samples.extend_from_slice(&app_blk);
                    }
                }

                let upd = update_group(
                    &enc.payload,
                    &upd_indices,
                    &upd_samples,
                    &upd_sizes,
                    if timed {
                        Some(upd_ticks.as_slice())
                    } else {
                        None
                    },
                    te,
                    &params,
                    layout,
                    flush,
                    &levels,
                )
                .unwrap_or_else(|e| panic!("iter {iter}: update_group failed: {e}"));
                let after = decode_group(&upd.payload).expect("decode after failed");

                let mut after_offsets = vec![0usize; after.block_sizes.len() + 1];
                for b in 0..after.block_sizes.len() {
                    after_offsets[b + 1] = after_offsets[b] + after.block_sizes[b] as usize;
                }

                for b in 0..num_blocks {
                    if b == target {
                        continue;
                    }
                    assert_eq!(
                        after.block_sizes[b], before.block_sizes[b],
                        "iter {iter}: untouched block {b} size changed"
                    );
                    assert_values_bit_identical(
                        &before.values[offsets[b]..offsets[b + 1]],
                        &after.values[after_offsets[b]..after_offsets[b + 1]],
                        &format!("iter {iter} update_group untouched block {b}"),
                    );
                    if timed {
                        let bt = before.times.as_ref().unwrap();
                        let at = after.times.as_ref().unwrap();
                        assert_eq!(
                            &bt[offsets[b]..offsets[b + 1]],
                            &at[after_offsets[b]..after_offsets[b + 1]],
                            "iter {iter}: untouched block {b} times changed"
                        );
                    }
                }
            }
            _ => {
                // `upsert_group` (upserts + delete ranges, preserving untouched blocks verbatim).
                let start = 10_000i64;
                let duration = 1_000i64;
                let num_blocks = 6usize;
                let mut ticks = Vec::new();
                let mut samples = Vec::new();
                let mut block_sizes = Vec::new();
                for b in 0..num_blocks {
                    let count = rng.range_usize(5, 25);
                    let (blk, _) = gen_block(&mut rng, count);
                    for (i, v) in blk.into_iter().enumerate() {
                        ticks.push(start + (b as i64) * duration + (i as i64) * 30 + 10);
                        samples.push(v);
                    }
                    block_sizes.push(count as i64);
                }
                let enc = encode_group(
                    &samples,
                    &block_sizes,
                    Some(&ticks),
                    TimeUnitCode::Milliseconds as u8,
                    0.0,
                    true,
                    &params,
                    layout,
                    flush,
                    &levels,
                    None,
                )
                .unwrap_or_else(|e| panic!("iter {iter}: encode_group failed: {e}"));
                let before = decode_group(&enc.payload).expect("decode before failed");

                // Touch blocks 1 (delete) and 3 (upsert); leave blocks 0, 2, 4, 5 untouched.
                let del_ranges = vec![(start + duration + 50, start + duration + 300)];
                let upsert_ticks = vec![
                    start + 3 * duration + 15,
                    start + 3 * duration + 100,
                    start + 3 * duration + 500,
                ];
                let (upsert_vals, _) = gen_block(&mut rng, upsert_ticks.len());
                let upd = upsert_group(
                    &enc.payload,
                    &upsert_vals,
                    &upsert_ticks,
                    &del_ranges,
                    Some(start),
                    Some(start + 10 * duration),
                    &BlockSizing::Fixed(100),
                    &params,
                    layout,
                    flush,
                    &levels,
                )
                .unwrap_or_else(|e| panic!("iter {iter}: upsert_group failed: {e}"));
                let after = decode_group(&upd.payload).expect("decode after failed");

                let mut bo = vec![0usize; before.block_sizes.len() + 1];
                let mut ao = vec![0usize; after.block_sizes.len() + 1];
                for b in 0..before.block_sizes.len() {
                    bo[b + 1] = bo[b] + before.block_sizes[b] as usize;
                }
                for b in 0..after.block_sizes.len() {
                    ao[b + 1] = ao[b] + after.block_sizes[b] as usize;
                }
                // With Fixed(100), touched blocks 1 and 3 stay single blocks, so indices match.
                for &b in &[0usize, 2, 4, 5] {
                    assert_eq!(after.block_sizes[b], before.block_sizes[b]);
                    assert_values_bit_identical(
                        &before.values[bo[b]..bo[b + 1]],
                        &after.values[ao[b]..ao[b + 1]],
                        &format!("iter {iter} upsert_group untouched block {b}"),
                    );
                    assert_eq!(
                        &before.times.as_ref().unwrap()[bo[b]..bo[b + 1]],
                        &after.times.as_ref().unwrap()[ao[b]..ao[b + 1]],
                    );
                }
            }
        }
    }
}

// ======================================================================================
// d. Mutation fuzzing tests (never panic on corrupt/adversarial inputs)
// ======================================================================================

fn seed_corpus(rng: &mut SplitMix64) -> Vec<Vec<u8>> {
    let params = default_params();
    let mut corpus = Vec::new();

    // 1. Untimed mixed blocks with NaNs, ±Inf, and decimal block.
    let mut s1 = vec![
        1.0,
        2.0,
        f64::NAN,
        -9999.0,
        f64::INFINITY,
        3.0,
        4.0,
        5.0,
        6.0,
    ];
    s1.extend((0..30).map(|i| (i as f64) * 0.01));
    corpus.push(
        encode_group(
            &s1,
            &[9, 0, 30],
            None,
            0,
            0.0,
            true,
            &params,
            ResidualLayout::Best,
            true,
            &[3],
            None,
        )
        .unwrap()
        .payload,
    );

    // 2. Timed irregular with whole-second ns ticks (`group_time_step` = 1_000_000_000) & escape.
    let s2: Vec<f64> = (0..40)
        .map(|i| {
            if i == 5 {
                f64::NEG_INFINITY
            } else {
                (i as f64) / 3.0
            }
        })
        .collect();
    let t2: Vec<i64> = (0..40)
        .map(|i| {
            let jitter_sec = if i % 7 == 0 { 2 } else { 1 };
            1_790_000_000_000_000_000i64 + (i as i64) * 1_000_000_000 + jitter_sec * 1_000_000_000
        })
        .collect();
    corpus.push(
        encode_group(
            &s2,
            &[20, 20],
            Some(&t2),
            TimeUnitCode::Nanoseconds as u8,
            0.0,
            true,
            &params,
            ResidualLayout::Heuristic,
            false,
            &[1],
            None,
        )
        .unwrap()
        .payload,
    );

    // 3. Empty group.
    corpus.push(
        encode_group(
            &[],
            &[],
            None,
            0,
            0.0,
            true,
            &params,
            ResidualLayout::Heuristic,
            true,
            &[1],
            None,
        )
        .unwrap()
        .payload,
    );

    // 4. Decimal grid (0.001 steps across multiple blocks).
    let dec_params = EncodeParams {
        grids: GRIDS_DECIMAL,
        ..params
    };
    let s4: Vec<f64> = (0..120)
        .map(|i| ((i as i64 * 17) % 500 - 250) as f64 / 1000.0)
        .collect();
    corpus.push(
        encode_group(
            &s4,
            &[60, 60],
            None,
            0,
            0.0,
            true,
            &dec_params,
            ResidualLayout::Best,
            true,
            &[3],
            None,
        )
        .unwrap()
        .payload,
    );

    // 5. GCD-scaled grid (multiples of 0.05 = 5 * 10^-2).
    let s5: Vec<f64> = (0..100)
        .map(|i| (1000 + ((i as i64 * 3) % 40)) as f64 * 0.05)
        .collect();
    corpus.push(
        encode_group(
            &s5,
            &[50, 50],
            None,
            0,
            0.0,
            true,
            &params,
            ResidualLayout::Best,
            false,
            &[3],
            None,
        )
        .unwrap()
        .payload,
    );

    // 6. Rational grids: 1/3 and 10/4095 (12-bit ADC).
    let mut s6: Vec<f64> = (0..80).map(|i| 10.0 + (i as f64) / 3.0).collect();
    s6.extend((0..80).map(|i| -5.0 + ((i * 7) % 200) as f64 * (10.0 / 4095.0)));
    corpus.push(
        encode_group(
            &s6,
            &[80, 80],
            None,
            0,
            0.0,
            true,
            &params,
            ResidualLayout::Best,
            true,
            &[3],
            None,
        )
        .unwrap()
        .payload,
    );

    // 7. Byte-plane layout (smooth low-residual sine wave).
    let s7: Vec<f64> = (0..256).map(|i| 50.0 * (i as f64 * 0.02).sin()).collect();
    corpus.push(
        encode_group(
            &s7,
            &[128, 128],
            None,
            0,
            0.0,
            true,
            &params,
            ResidualLayout::Heuristic,
            true,
            &[1],
            None,
        )
        .unwrap()
        .payload,
    );

    // 8. Bit-plane layout (wide white-noise residuals forcing bit planes under Heuristic).
    let s8: Vec<f64> = (0..256).map(|_| rng.next_signed_f64() * 1e4).collect();
    corpus.push(
        encode_group(
            &s8,
            &[128, 128],
            None,
            0,
            0.0,
            true,
            &EncodeParams {
                grids: GRIDS_BINARY,
                ..params
            },
            ResidualLayout::Heuristic,
            true,
            &[1],
            None,
        )
        .unwrap()
        .payload,
    );

    // 9. Wide-time blocks (> 2^32 tick gap exercising 64-bit time residual planes).
    let s9: Vec<f64> = (0..40).map(|i| i as f64 * 0.5).collect();
    let mut t9 = Vec::with_capacity(40);
    let mut cur_t = 1_000_000i64;
    for i in 0..40 {
        t9.push(cur_t);
        cur_t += if i == 10 || i == 25 {
            1i64 << 35
        } else {
            100 + (i as i64) * 3
        };
    }
    corpus.push(
        encode_group(
            &s9,
            &[20, 20],
            Some(&t9),
            TimeUnitCode::Microseconds as u8,
            0.0,
            true,
            &params,
            ResidualLayout::Best,
            true,
            &[3],
            None,
        )
        .unwrap()
        .payload,
    );

    // 10. Extreme magnitudes: ±DBL_MAX paired with subnormals and ±0.0.
    let s10 = vec![
        f64::MAX,
        -f64::MAX,
        0.0,
        -0.0,
        5e-324,
        -5e-324,
        f64::MIN_POSITIVE,
        -f64::MIN_POSITIVE,
        f64::MAX * 0.5,
        -f64::MAX * 0.5,
        1e-310,
        -1e-310,
    ];
    corpus.push(
        encode_group(
            &s10,
            &[6, 6],
            None,
            0,
            0.0,
            true,
            &params,
            ResidualLayout::Best,
            false,
            &[3],
            None,
        )
        .unwrap()
        .payload,
    );

    // 11. Repeated escapes (smooth signal with many repeated sentinel spikes and non-finite values).
    let s11: Vec<f64> = (0..160)
        .map(|i| match i % 19 {
            0 => -9999.0,
            5 => 1e7,
            11 => f64::NAN,
            13 => f64::INFINITY,
            17 => f64::NEG_INFINITY,
            _ => 10.0 + (i as f64 * 0.03).cos(),
        })
        .collect();
    corpus.push(
        encode_group(
            &s11,
            &[80, 80],
            None,
            0,
            0.0,
            true,
            &params,
            ResidualLayout::Best,
            true,
            &[3],
            None,
        )
        .unwrap()
        .payload,
    );

    // 12. Tagged multi-series untimed group (3 series with empty block and escapes).
    corpus.push(
        encode_tagged_group(
            &[
                TaggedSeries {
                    tag: "PLANT.U1.TI-101",
                    samples: &s1,
                    block_sizes: &[9, 0, 30],
                    ticks: None,
                    tolerance: None,
                },
                TaggedSeries {
                    tag: "PLANT.U1.PI-202",
                    samples: &s5,
                    block_sizes: &[50, 50],
                    ticks: None,
                    tolerance: None,
                },
                TaggedSeries {
                    tag: "PLANT.U1.FI-303",
                    samples: &[],
                    block_sizes: &[],
                    ticks: None,
                    tolerance: None,
                },
            ],
            0,
            0.0,
            &params,
            ResidualLayout::Best,
            true,
            &[3],
            SeriesOrder::Shape,
        )
        .unwrap()
        .group
        .payload,
    );

    // 13. Tagged multi-series timed group with overlapping timestamps across series.
    let t13_a: Vec<i64> = (0..40).map(|i| 1_700_000_000 + i * 10).collect();
    let t13_b: Vec<i64> = (0..40).map(|i| 1_700_000_000 + i * 10 + (i % 3)).collect();
    corpus.push(
        encode_tagged_group(
            &[
                TaggedSeries {
                    tag: "alpha",
                    samples: &s2,
                    block_sizes: &[20, 20],
                    ticks: Some(&t13_a),
                    tolerance: None,
                },
                TaggedSeries {
                    tag: "beta",
                    samples: &s9,
                    block_sizes: &[20, 20],
                    ticks: Some(&t13_b),
                    tolerance: None,
                },
            ],
            TimeUnitCode::Seconds as u8,
            0.0,
            &params,
            ResidualLayout::Best,
            true,
            &[3],
            SeriesOrder::Shape,
        )
        .unwrap()
        .group
        .payload,
    );

    corpus
}

/// Verifies structural consistency and decode determinism whenever a fuzzed payload decodes.
fn assert_valid_decode(payload: &[u8], dec: &signewton_codec::decoder::DecodedGroup) {
    let header = signewton_codec::format::parse_header(payload)
        .expect("decoded payload must have a valid header");
    assert_eq!(dec.block_sizes.len(), header.num_blocks);
    assert_eq!(dec.values.len(), header.num_samples);
    assert!(dec.block_sizes.iter().all(|&s| s >= 0));
    let sum: usize = dec.block_sizes.iter().map(|&s| s as usize).sum();
    assert_eq!(sum, dec.values.len());
    if let Some(ref times) = dec.times {
        assert_eq!(times.len(), dec.values.len());
        assert_ne!(dec.time_unit, 0);
    } else {
        assert_eq!(dec.time_unit, 0);
    }
    let dec2 = decode_group(payload).expect("re-decoding a valid payload must succeed");
    assert_eq!(dec2.block_sizes, dec.block_sizes);
    assert_eq!(dec2.times, dec.times);
    assert_eq!(dec2.time_unit, dec.time_unit);
    assert_values_bit_identical(&dec.values, &dec2.values, "decode determinism");
}

#[test]
fn fuzz_decode_raw() {
    let iters = fuzz_iters();
    let mut rng = SplitMix64::new(fuzz_seed() ^ 0x9999_AAAA_BBBB_CCCC);
    let corpus = seed_corpus(&mut rng);

    for iter in 0..iters {
        let mutated = if iter % 3 == 0 {
            // Pure random bytes of length 0..=128.
            let len = rng.range_usize(0, 129);
            (0..len).map(|_| rng.next_u64() as u8).collect::<Vec<u8>>()
        } else {
            // Mutated valid payload (bit flips, byte overwrites, truncation, or extension).
            let mut buf = rng.choose(&corpus).clone();
            match rng.range_usize(0, 4) {
                0 => {
                    let flips = rng.range_usize(1, 6);
                    for _ in 0..flips {
                        if !buf.is_empty() {
                            let idx = rng.range_usize(0, buf.len());
                            buf[idx] ^= 1u8 << rng.range_usize(0, 8);
                        }
                    }
                }
                1 => {
                    let new_len = rng.range_usize(0, buf.len().max(1));
                    buf.truncate(new_len);
                }
                2 => {
                    let extra = rng.range_usize(1, 32);
                    for _ in 0..extra {
                        buf.push(rng.next_u64() as u8);
                    }
                }
                _ => {
                    // Mutate header bytes specifically.
                    if buf.len() >= HEADER_BYTES {
                        let idx = rng.range_usize(0, HEADER_BYTES);
                        buf[idx] = rng.next_u64() as u8;
                    }
                }
            }
            buf
        };
        if let Ok(dec) = decode_group(&mutated) {
            assert_valid_decode(&mutated, &dec);
        }
    }
}

#[test]
fn fuzz_decode_recompressed_body() {
    let iters = fuzz_iters();
    let mut rng = SplitMix64::new(fuzz_seed() ^ 0xDDDD_EEEE_FFFF_0001);
    let corpus = seed_corpus(&mut rng);
    let decompressed: Vec<(Vec<u8>, Vec<u8>)> = corpus
        .iter()
        .filter_map(|p| {
            let hdr_len = payload_header_len(p)?;
            let body = raw_zstd_decompress(p)?;
            Some((p[..hdr_len].to_vec(), body))
        })
        .collect();
    assert!(!decompressed.is_empty());

    for _ in 0..iters {
        let (orig_hdr, orig_body) = rng.choose(&decompressed);
        let mut hdr = orig_hdr.clone();
        let mut body = orig_body.clone();

        let num_mutations = rng.range_usize(1, 5);
        for _ in 0..num_mutations {
            if rng.bool(1, 5) || body.is_empty() {
                let idx = rng.range_usize(0, hdr.len());
                hdr[idx] = rng.next_u64() as u8;
            } else {
                let idx = rng.range_usize(0, body.len());
                body[idx] = rng.next_u64() as u8;
            }
        }
        // Occasionally truncate or extend the uncompressed body before recompressing.
        if rng.bool(1, 6) && !body.is_empty() {
            let new_len = rng.range_usize(0, body.len());
            body.truncate(new_len);
        } else if rng.bool(1, 6) {
            let extra = rng.range_usize(1, 17);
            for _ in 0..extra {
                body.push(rng.next_u64() as u8);
            }
        }

        let payload = raw_zstd_recompress(&hdr, &body);
        if let Ok(dec) = decode_group(&payload) {
            assert_valid_decode(&payload, &dec);
        }
    }
}

#[test]
fn fuzz_update_corrupt_payload() {
    let iters = fuzz_iters();
    let mut rng = SplitMix64::new(fuzz_seed() ^ 0x1357_2468_ABCD_EF01);
    let corpus = seed_corpus(&mut rng);
    let decompressed: Vec<(Vec<u8>, Vec<u8>)> = corpus
        .iter()
        .filter_map(|p| {
            let hdr_len = payload_header_len(p)?;
            let body = raw_zstd_decompress(p)?;
            Some((p[..hdr_len].to_vec(), body))
        })
        .collect();
    let params = default_params();

    for iter in 0..iters {
        let payload = if iter % 2 == 0 {
            let mut buf = rng.choose(&corpus).clone();
            if !buf.is_empty() {
                let idx = rng.range_usize(0, buf.len());
                buf[idx] ^= 1u8 << rng.range_usize(0, 8);
            }
            buf
        } else {
            let (orig_hdr, orig_body) = rng.choose(&decompressed);
            let mut hdr = orig_hdr.clone();
            let mut body = orig_body.clone();
            let flips = rng.range_usize(1, 4);
            for _ in 0..flips {
                if rng.bool(1, 4) || body.is_empty() {
                    let idx = rng.range_usize(0, hdr.len());
                    hdr[idx] = rng.next_u64() as u8;
                } else {
                    let idx = rng.range_usize(0, body.len());
                    body[idx] = rng.next_u64() as u8;
                }
            }
            raw_zstd_recompress(&hdr, &body)
        };

        let _ = update_group(
            &payload,
            &[0],
            &[1.0, 2.0, 3.0],
            &[3],
            None,
            0.0,
            &params,
            ResidualLayout::Heuristic,
            true,
            &[1],
        );
        let _ = update_group(
            &payload,
            &[0],
            &[1.0, 2.0, 3.0],
            &[3],
            Some(&[1_000_000, 1_001_000, 1_002_000]),
            0.0,
            &params,
            ResidualLayout::Heuristic,
            true,
            &[1],
        );
        let _ = upsert_group(
            &payload,
            &[1.0, 2.0],
            &[1_000_000, 1_000_500],
            &[(1_000_200, 1_000_400)],
            Some(1_000_000),
            None,
            &BlockSizing::Fixed(100),
            &params,
            ResidualLayout::Heuristic,
            true,
            &[1],
        );
    }
}

#[test]
fn tagged_multi_series_roundtrip_escapes_and_edges() {
    let params = default_params();

    // Three series with escaped values (±inf, repeat escapes, finite sentinel outliers),
    // NaN, overlapping timestamps, empty blocks, and a 0-block series in between.
    let mut s1: Vec<f64> = (0..120).map(|i| 20.0 + (i as f64) * 0.1).collect();
    s1[5] = f64::INFINITY;
    s1[6] = f64::INFINITY;
    s1[40] = -9999.0;
    s1[90] = f64::NEG_INFINITY;
    let b1 = [60i64, 0, 60];
    let t1: Vec<i64> = (0..120).map(|i| 1_700_000_000 + i * 10).collect();

    let mut s2: Vec<f64> = (0..100).map(|i| 100.0 + ((i % 7) as f64) * 0.5).collect();
    s2[0] = f64::NEG_INFINITY;
    s2[15] = 1e9;
    s2[16] = 1e9;
    s2[50] = f64::NAN;
    s2[88] = f64::INFINITY;
    let b2 = [50i64, 50];
    // Starts earlier than s1 to exercise per-series time chain restart + group_time_step.
    let t2: Vec<i64> = (0..100).map(|i| 1_699_990_000 + i * 20).collect();

    let s3: Vec<f64> = Vec::new();
    let b3: [i64; 0] = [];
    let t3: Vec<i64> = Vec::new();

    let inputs = [
        TaggedSeries {
            tag: "U1.TI-101",
            samples: &s1,
            block_sizes: &b1,
            ticks: Some(&t1),
            tolerance: None,
        },
        TaggedSeries {
            tag: "U1.EMPTY",
            samples: &s3,
            block_sizes: &b3,
            ticks: Some(&t3),
            tolerance: None,
        },
        TaggedSeries {
            tag: "U2.PIC-202",
            samples: &s2,
            block_sizes: &b2,
            ticks: Some(&t2),
            tolerance: None,
        },
    ];

    for order in [SeriesOrder::Shape, SeriesOrder::Tag, SeriesOrder::Input] {
        let enc = encode_tagged_group(
            &inputs,
            TimeUnitCode::Seconds as u8,
            0.0,
            &params,
            ResidualLayout::Best,
            true,
            &[3],
            order,
        )
        .expect("encode_tagged_group succeeds");
        let dec = decode_group(&enc.group.payload).expect("decode_group succeeds");
        let table = dec
            .series
            .as_ref()
            .expect("tagged group carries SeriesTable");
        assert_eq!(table.tags.len(), 3);
        assert_eq!(
            table.block_counts.iter().sum::<usize>(),
            dec.block_sizes.len()
        );

        // Verify each series decodes bit-for-bit identically to encoding it alone.
        let mut block_off = 0usize;
        let mut sample_off = 0usize;
        for (si, tag) in table.tags.iter().enumerate() {
            let n_blocks = table.block_counts[si];
            let sizes = &dec.block_sizes[block_off..block_off + n_blocks];
            let n_samples: usize = sizes.iter().map(|&v| v as usize).sum();
            let got_v = &dec.values[sample_off..sample_off + n_samples];
            let got_t = &dec.times.as_ref().unwrap()[sample_off..sample_off + n_samples];

            let src = inputs.iter().find(|s| s.tag == tag).unwrap();
            let alone = encode_group(
                src.samples,
                src.block_sizes,
                src.ticks,
                TimeUnitCode::Seconds as u8,
                0.0,
                false,
                &params,
                ResidualLayout::Best,
                true,
                &[3],
                None,
            )
            .expect("single encode_group succeeds");
            let dec_alone = decode_group(&alone.payload).expect("single decode_group succeeds");
            assert_eq!(sizes, src.block_sizes);
            assert_eq!(got_v.len(), dec_alone.values.len());
            for (&a, &b) in got_v.iter().zip(dec_alone.values.iter()) {
                assert!(
                    (a.is_nan() && b.is_nan()) || a.to_bits() == b.to_bits(),
                    "order={order:?} tag={tag}: {a:?} != {b:?}"
                );
            }
            assert_eq!(got_t, src.ticks.unwrap());

            block_off += n_blocks;
            sample_off += n_samples;
        }

        // Updating a multi-series tagged group must be rejected.
        let upd_err = update_group(
            &enc.group.payload,
            &[0],
            &[1.0, 2.0],
            &[2],
            Some(&[1_700_000_000, 1_700_000_010]),
            0.0,
            &params,
            ResidualLayout::Best,
            true,
            &[3],
        );
        assert!(upd_err.is_err());
    }

    // Single-series tagged group preserves its tag through update_group.
    let single = encode_tagged_group(
        &inputs[..1],
        TimeUnitCode::Seconds as u8,
        0.0,
        &params,
        ResidualLayout::Best,
        true,
        &[3],
        SeriesOrder::Input,
    )
    .expect("single tagged encode succeeds");
    let upd = update_group(
        &single.group.payload,
        &[3],
        &[25.0, 26.0],
        &[2],
        Some(&[1_700_002_000, 1_700_002_010]),
        0.0,
        &params,
        ResidualLayout::Best,
        true,
        &[3],
    )
    .expect("single tagged update succeeds");
    let dec_upd = decode_group(&upd.payload).expect("decode updated single tagged");
    let tbl = dec_upd.series.as_ref().expect("tag preserved after update");
    assert_eq!(tbl.tags, vec!["U1.TI-101"]);
    assert_eq!(tbl.block_counts, vec![4]);
}

#[test]
fn regression_fixed_point_high_noise_floor() {
    // Re-encoding decoded data must be a fixed point even when noise_floor_sigma > 0.5
    // (where quantization variance raises sigma by up to sqrt(1 + f^2/12)).
    let mut rng = SplitMix64::new(0xF00D_1234);
    for &nf in &[1.0, 2.0] {
        let mut params = default_params();
        params.noise_factor = nf;
        for _ in 0..80 {
            let n = 256usize;
            let mut vals = Vec::with_capacity(n);
            let mut cur = 0.0;
            for _ in 0..n {
                // Smooth drift + white noise of sigma ~ 1 so noise_rho > NOISE_GATE.
                let u1 = rng.next_f64().max(1e-12);
                let u2 = rng.next_f64();
                let z = (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos();
                cur += 0.02;
                vals.push(cur + z);
            }
            let bs = [n as i64];
            let enc1 = encode_group(
                &vals,
                &bs,
                None,
                0,
                0.0,
                false,
                &params,
                ResidualLayout::Best,
                true,
                &[3],
                None,
            )
            .expect("first encode succeeds");
            let dec1 = decode_group(&enc1.payload).expect("first decode succeeds");
            let enc2 = encode_group(
                &dec1.values,
                &bs,
                None,
                0,
                0.0,
                false,
                &params,
                ResidualLayout::Best,
                true,
                &[3],
                None,
            )
            .expect("second encode succeeds");
            let dec2 = decode_group(&enc2.payload).expect("second decode succeeds");
            assert_eq!(
                dec1.values, dec2.values,
                "fixed point broke at noise_factor={nf}"
            );
        }
    }
}

#[test]
fn regression_absolute_tolerance_preserves_exact_binary_grid() {
    // Data already exact on 2^quant_exp (within tolerance) must stay on that grid rather than
    // being re-rounded onto a coarser scaled tolerance grid (e.g. 0.25 -> 0.28125).
    let tol = 0.09375; // 2*tol = 0.1875 -> tol_exp = -3 (step 0.125), tol_num = 24 on 2^-7
    let mut params = default_params();
    params.tolerance_exp = tolerance_exponent(tol);
    params.tol_step = tolerance_step(tol);
    // Exact multiples of 0.125 = 2^-3 (span >= 65535*2^-3? No, keep span moderate so quant_exp = -3).
    let vals: Vec<f64> = (0..128).map(|i| ((i % 17) as f64 - 8.0) * 0.125).collect();
    let bs = [vals.len() as i64];
    let enc = encode_group(
        &vals,
        &bs,
        None,
        0,
        0.0,
        false,
        &params,
        ResidualLayout::Best,
        true,
        &[3],
        None,
    )
    .expect("encode with absolute_tolerance succeeds");
    let dec = decode_group(&enc.payload).expect("decode succeeds");
    assert_eq!(
        dec.values, vals,
        "exact binary-grid values moved under absolute_tolerance"
    );
}

#[test]
fn regression_short_rational_grid_not_skipped_by_chance_gcd() {
    // A short (>8 sample) block on a 1/3 rational grid whose rounded binary indices happen to
    // share gcd > 1 must still reach the rational-grid search and decode bit-exact.
    let params = default_params();
    // 13 samples on 1/3 grid: find a deterministic short sequence where rounded binary indices
    // share gcd >= 2 and verify exact 1/3 recovery.
    let mut rng = SplitMix64::new(0x1337_C0DE);
    for _ in 0..40 {
        let len = 13usize;
        let base = rng.range_i64(-50, 50);
        let vals: Vec<f64> = (0..len)
            .map(|_| ((base + rng.range_i64(-20, 20)) as f64) / 3.0)
            .collect();
        let bs = [len as i64];
        let enc = encode_group(
            &vals,
            &bs,
            None,
            0,
            0.0,
            false,
            &params,
            ResidualLayout::Best,
            true,
            &[3],
            None,
        )
        .expect("encode 1/3 short block succeeds");
        let dec = decode_group(&enc.payload).expect("decode 1/3 short block succeeds");
        assert_eq!(
            dec.values, vals,
            "1/3 rational grid lost exactness on 13-sample block"
        );
    }
}

// ======================================================================================
// e. upsert against a naive model (public API)
// ======================================================================================

/// `signewton_codec::upsert` through the public API against `guarantees::upsert_model`: new ticks
/// colliding with stored ones (replacing them), new ticks sharing a timestamp (all kept, in
/// order), unsorted overlapping delete ranges, start/end bounds (rejected exactly when a new
/// tick falls outside), stored times that were rounded at encode, and both block sizings.
#[test]
fn prop_upsert_matches_model() {
    use signewton_codec::{
        upsert, BlockSizing as ApiSizing, Params, TimeBlockSizing, UpsertOptions,
    };
    let iters = fuzz_iters();
    let mut rng = SplitMix64::new(fuzz_seed() ^ 0x5555_6666_7777_8888);
    let mut checked = 0usize;
    for iter in 0..iters {
        // A timed group: 1..6 blocks of 0..300 samples on a jittered clock.
        let num_blocks = rng.range_usize(1, 7);
        let block_sizes: Vec<i64> = (0..num_blocks)
            .map(|_| rng.range_usize(0, 300) as i64)
            .collect();
        let total: usize = block_sizes.iter().map(|&s| s as usize).sum();
        if total == 0 {
            continue;
        }
        let step = rng.range_i64(1, 1000);
        let start = rng.range_i64(-1_000_000, 1_000_000);
        let mut ticks = Vec::with_capacity(total);
        let mut t = start;
        for _ in 0..total {
            ticks.push(t);
            t += match rng.range_usize(0, 10) {
                0 => 0,
                1 => step * rng.range_i64(2, 50),
                _ => step + rng.range_i64(-(step / 4), step / 4),
            }
            .max(0);
        }
        let values: Vec<f64> = (0..total)
            .map(|i| (i as f64 * 0.05).sin() * 100.0 + rng.next_signed_f64())
            .collect();
        let rounded = rng.bool(1, 3);
        let (params, _, _, _) = gen_params(&mut rng);
        let enc = encode_group(
            &values,
            &block_sizes,
            Some(&ticks),
            TimeUnitCode::Milliseconds as u8,
            if rounded { 0.2 } else { 0.0 },
            true,
            &params,
            ResidualLayout::Heuristic,
            false,
            &[1],
            None,
        )
        .unwrap();
        let stored = decode_group(&enc.payload).unwrap().times.unwrap();
        let (lo, hi) = (stored[0], stored[total - 1]);

        // New samples: some on stored ticks, some repeated, some outside the old span.
        let n_new = rng.range_usize(0, 40);
        let mut new_ticks: Vec<i64> = (0..n_new)
            .map(|_| match rng.range_usize(0, 4) {
                0 => stored[rng.range_usize(0, total)],
                1 => rng.range_i64(lo - 5 * step, hi + 5 * step),
                _ => rng.range_i64(lo, hi),
            })
            .collect();
        if n_new > 1 && rng.bool(1, 2) {
            let k = rng.range_usize(0, n_new);
            new_ticks.push(new_ticks[k]);
        }
        new_ticks.sort_unstable();
        let new_values: Vec<f64> = (0..new_ticks.len())
            .map(|_| rng.next_signed_f64() * 200.0)
            .collect();
        let delete_ranges: Vec<(i64, i64)> = (0..rng.range_usize(0, 4))
            .map(|_| {
                let a = rng.range_i64(lo - step, hi + step);
                (a, a + rng.range_i64(0, 40 * step))
            })
            .collect();
        let start_time = rng.bool(1, 4).then(|| rng.range_i64(lo - step, hi));
        let end_time = rng.bool(1, 4).then(|| rng.range_i64(lo, hi + 2 * step));

        let api_params = Params::default()
            .with_quantize_bits(params.min_bits, params.max_bits)
            .with_noise_floor_sigma(params.noise_factor);
        let sizing = if rng.bool(1, 2) {
            ApiSizing::Fixed(rng.range_usize(1, 400))
        } else {
            ApiSizing::Time(TimeBlockSizing::default().with_preferred_size(rng.range_usize(1, 300)))
        };
        let mut opts = UpsertOptions::default()
            .with_params(api_params)
            .with_delete_ranges(&delete_ranges)
            .with_block_sizing(sizing);
        opts.start_time = start_time;
        opts.end_time = end_time;
        let res = upsert(&enc.payload, &new_values, &new_ticks, &opts);

        let out_of_bounds = new_ticks
            .first()
            .is_some_and(|&t| start_time.is_some_and(|s| t < s))
            || new_ticks
                .last()
                .is_some_and(|&t| end_time.is_some_and(|e| t >= e))
            || matches!((start_time, end_time), (Some(s), Some(e)) if e < s);
        match res {
            Err(e) if out_of_bounds => {
                let _ = e;
                continue;
            }
            Err(e) => panic!("iter {iter}: valid upsert failed: {e}"),
            Ok(_) if out_of_bounds => panic!(
                "iter {iter}: upsert accepted new ticks outside [{start_time:?}, {end_time:?})"
            ),
            Ok(up) => {
                let enc_params = api_params.to_encode_params(0.0).unwrap();
                guarantees::check_upsert(
                    &enc.payload,
                    &new_ticks,
                    &new_values,
                    &delete_ranges,
                    &enc_params,
                    &up.payload,
                    &up.indices,
                    &up.block_min,
                    &up.block_max,
                )
                .unwrap_or_else(|e| panic!("iter {iter}: {e}"));
                checked += 1;
            }
        }
    }
    assert!(
        checked * 2 >= iters / 2,
        "only {checked} of {iters} upserts checked"
    );
}

/// A near-constant negative block (a few ulps wide) planned a step far below an ulp, so its
/// base index passed 2^63 and saturated to i64::MIN; the common-factor fold then shifted that
/// into an in-range anchor, and [-1000, -1000 - 3 ulps, ..] decoded as -64. Found by the
/// libFuzzer `roundtrip` target's range-bound check.
#[test]
fn regression_near_constant_negative_block_saturated_base_index() {
    for (base, ulps) in [(-1000.0f64, 3.0), (-7.0, 6.0), (-1.0773087426743213, 15.0)] {
        let ulp = base.abs().next_up() - base.abs();
        let samples: Vec<f64> = (0..10)
            .map(|i| base - ulps * ulp * f64::from(i % 2))
            .collect();
        let enc = encode_group(
            &samples,
            &[10],
            None,
            0,
            0.0,
            false,
            &default_params(),
            ResidualLayout::Heuristic,
            false,
            &[1],
            None,
        )
        .unwrap();
        let dec = decode_group(&enc.payload).unwrap();
        assert_values_bit_identical(&dec.values, &samples, &format!("base {base}"));
    }
}

/// Splicing reads a regular block's last tick, `start + (len - 1) * step * ref`, straight from
/// the time columns. A corrupt step overflowed even i128 there (a panic with overflow checks,
/// a silent wrap and a wrong touched-block set without): `upsert` and `concat` must reject the
/// metadata the decoder rejects. Found by the libFuzzer `update_splice` target.
#[test]
fn regression_splice_rejects_overflowing_regular_time_metadata() {
    use signewton_codec::format::{time_ref_quotients_start, time_steps_start};
    use signewton_codec::group::concat_groups;

    let samples: Vec<f64> = (0..40).map(f64::from).collect();
    // A 1-tick clock: no group_time_step trailer, so the step column is used as stored.
    let ticks: Vec<i64> = (0..40).map(|i| 1_000 + i).collect();
    let enc = encode_group(
        &samples,
        &[20, 20],
        Some(&ticks),
        TimeUnitCode::Milliseconds as u8,
        0.0,
        false,
        &default_params(),
        ResidualLayout::Heuristic,
        false,
        &[1],
        None,
    )
    .unwrap();
    let hdr_len = payload_header_len(&enc.payload).unwrap();
    let mut body = raw_zstd_decompress(&enc.payload).unwrap();
    // Block 1's step and reference quotient, stored byte-planed (byte k of block b at
    // col + k * num_blocks + b): 19 * (2^63 - 1) * (2^64 - 1) overflows i128.
    for (col, value) in [
        (time_steps_start(2), i64::MAX as u64),
        (time_ref_quotients_start(2), u64::MAX),
    ] {
        for k in 0..8 {
            body[col + k * 2 + 1] = (value >> (8 * k)) as u8;
        }
    }
    let bad = raw_zstd_recompress(&enc.payload[..hdr_len], &body);
    assert!(decode_group(&bad).is_err(), "the decoder rejects the step");
    // Touches block 0 only, so without the check block 1 was carried over unread.
    let upserted = upsert_group(
        &bad,
        &[1.0],
        &[1_005],
        &[],
        None,
        None,
        &BlockSizing::Fixed(64),
        &default_params(),
        ResidualLayout::Heuristic,
        false,
        &[1],
    );
    assert!(
        upserted.is_err(),
        "upsert accepted an overflowing time step"
    );
    let concatenated = concat_groups(&[&bad], ResidualLayout::Heuristic, false, &[1]);
    assert!(
        concatenated.is_err(),
        "concat accepted an overflowing time step"
    );
}
