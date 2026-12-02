// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Garry Boyer
//! libFuzzer target: structure-aware encode -> decode roundtrip for `signewton_codec`.
//!
//! Parses fuzzer bytes into a bounded block group (1..=8 blocks, up to 256 samples total),
//! randomized `EncodeParams`, layout/flush settings, and optional timestamps, then asserts:
//! - `encode_group` succeeds without panicking or erroring on valid inputs.
//! - `decode_group` always succeeds on the encoded payload.
//! - `block_sizes` match, NaN and ±Inf positions/signs are preserved, finite inputs decode finite,
//!   and `block_min`/`block_max`/`block_mean` are finite whenever a block has any finite sample.

#![no_main]

use signewton_codec::compress::ResidualLayout;
use signewton_codec::decoder::decode_group;
use signewton_codec::encoder::EncodeParams;
use signewton_codec::grids::{
    tolerance_exponent, tolerance_step, GRIDS_BINARY, GRIDS_DECIMAL, GRIDS_RATIONAL, NO_FLOOR_EXP,
};
use signewton_codec::group::{encode_group, encode_tagged_group, SeriesOrder, TaggedSeries};
use libfuzzer_sys::fuzz_target;

#[path = "../../crates/signewton-codec/tests/common/guarantees.rs"]
mod guarantees;

const MAX_FUZZ_BLOCKS: usize = 8;
const MAX_FUZZ_SAMPLES: usize = 256;

struct ByteCursor<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> ByteCursor<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }

    fn next_u8(&mut self) -> u8 {
        if self.pos < self.data.len() {
            let b = self.data[self.pos];
            self.pos += 1;
            b
        } else {
            0
        }
    }

    fn next_u16(&mut self) -> u16 {
        let lo = self.next_u8();
        let hi = self.next_u8();
        u16::from_le_bytes([lo, hi])
    }

    fn next_u64(&mut self) -> u64 {
        let mut buf = [0u8; 8];
        for b in &mut buf {
            *b = self.next_u8();
        }
        u64::from_le_bytes(buf)
    }
}

fn parse_sample(cur: &mut ByteCursor<'_>, mode: u8) -> f64 {
    match mode & 0x07 {
        // Raw IEEE-754 bit pattern (covers NaN, ±Inf, subnormals, ±DBL_MAX, -0.0, etc.).
        0 => f64::from_bits(cur.next_u64()),
        // Targeted extreme and boundary values.
        1 => match cur.next_u8() % 12 {
            0 => 0.0,
            1 => -0.0,
            2 => f64::MAX,
            3 => f64::MIN,
            4 => f64::MIN_POSITIVE,
            5 => -f64::MIN_POSITIVE,
            6 => f64::from_bits(1),
            7 => f64::from_bits(1 | (1u64 << 63)),
            8 => f64::NAN,
            9 => f64::INFINITY,
            10 => f64::NEG_INFINITY,
            _ => 1e300,
        },
        // Decimal-like values (hundredths / thousandths).
        2 | 3 => {
            let n = cur.next_u16() as i16 as f64;
            n / 100.0
        }
        // Rational-like values (e.g. thirds / eighths / twelfths).
        4 | 5 => {
            let n = cur.next_u16() as i16 as f64;
            let den = match cur.next_u8() % 4 {
                0 => 3.0,
                1 => 6.0,
                2 => 12.0,
                _ => 8.0,
            };
            n / den
        }
        // Moderate finite values around an integer scale.
        _ => (cur.next_u16() as i16 as f64) * 0.125,
    }
}

fuzz_target!(|data: &[u8]| {
    if data.len() < 16 {
        return;
    }

    let mut cur = ByteCursor::new(data);

    // Build EncodeParams from fuzzer bytes.
    let min_bits = (cur.next_u8() % 16) + 1;
    let max_bits = min_bits + (cur.next_u8() % (17 - min_bits));
    let orders_mask = (cur.next_u8() & 0x0F).max(1);
    let grids = match cur.next_u8() % 3 {
        0 => GRIDS_BINARY,
        1 => GRIDS_DECIMAL,
        _ => GRIDS_RATIONAL,
    };
    let noise_factor = match cur.next_u8() % 6 {
        0 => 0.0,
        1 => 0.25,
        2 => 0.5,
        3 => 1.0,
        4 => 2.0,
        _ => 4.0,
    };
    let target_bits = match cur.next_u8() % 5 {
        0 => 0.0,
        1 => 2.0,
        2 => 4.0,
        3 => 8.0,
        _ => 12.0,
    };
    let abs_tol = match cur.next_u8() % 6 {
        0 => 0.0,
        1 => 1e-9,
        2 => 1e-3,
        3 => 0.05,
        4 => 1.0,
        _ => 1e100,
    };
    let (tolerance_exp, tol_step) = if abs_tol > 0.0 {
        (tolerance_exponent(abs_tol), tolerance_step(abs_tol))
    } else {
        (NO_FLOOR_EXP, 0.0)
    };
    let params = EncodeParams {
        min_bits,
        max_bits,
        orders_mask,
        noise_factor,
        target_bits,
        grids,
        tolerance_exp,
        tol_step,
    };

    let flags = cur.next_u8();
    let residual_layout = if (flags & 1) == 0 {
        ResidualLayout::Heuristic
    } else {
        ResidualLayout::Best
    };
    let flush = (flags & 2) != 0;
    let timed = (flags & 4) != 0;
    let snap = (flags & 8) != 0;
    let time_unit = if timed { ((flags >> 4) % 4) + 1 } else { 0 };
    let time_error = if timed {
        // Valid `time_error`s are 0..=MAX_TIME_ERROR (0.5), as shares of an interval.
        match cur.next_u8() % 5 {
            0 => 0.0,
            1 => 0.01,
            2 => 0.05,
            3 => 0.2,
            _ => 0.5,
        }
    } else {
        0.0
    };

    // Partition up to MAX_FUZZ_SAMPLES across 1..=MAX_FUZZ_BLOCKS blocks.
    let num_blocks = usize::from((cur.next_u8() % MAX_FUZZ_BLOCKS as u8) + 1);
    let mut block_sizes = Vec::with_capacity(num_blocks);
    let mut total_samples = 0usize;
    for _ in 0..num_blocks {
        let remaining = MAX_FUZZ_SAMPLES - total_samples;
        let sz = if remaining == 0 {
            0
        } else {
            usize::from(cur.next_u8()) % (remaining.min(64) + 1)
        };
        block_sizes.push(sz as i64);
        total_samples += sz;
    }

    // Generate samples with per-block distribution modes so both smooth and extreme blocks occur.
    let mut samples = Vec::with_capacity(total_samples);
    for &sz in &block_sizes {
        let block_mode = cur.next_u8();
        let mixed = (block_mode & 0x08) != 0;
        for _ in 0..sz {
            let sample_mode = if mixed { cur.next_u8() } else { block_mode };
            samples.push(parse_sample(&mut cur, sample_mode));
        }
    }

    // Generate valid non-decreasing timestamps if timed (never i64::MIN, which is NaT).
    let ticks_vec: Option<Vec<i64>> = if timed {
        let mut ticks = Vec::with_capacity(total_samples);
        let mut current = (cur.next_u16() as i16 as i64) * 1_000_000;
        let regular_step = i64::from(cur.next_u8() % 16);
        let irregular = (cur.next_u8() & 1) != 0;
        for _ in 0..total_samples {
            ticks.push(current);
            let delta = if irregular {
                i64::from(cur.next_u16())
            } else {
                regular_step
            };
            current = current.saturating_add(delta);
        }
        Some(ticks)
    } else {
        None
    };

    let tagged = (flags & 0x80) != 0;
    if tagged {
        let num_series = usize::from((cur.next_u8() % 4) + 1);
        let order = match cur.next_u8() % 3 {
            0 => SeriesOrder::Shape,
            1 => SeriesOrder::Tag,
            _ => SeriesOrder::Input,
        };
        let mut counts = vec![0usize; num_series];
        for b in 0..num_blocks {
            counts[b % num_series] += 1;
        }
        let tags: Vec<String> = (0..num_series).map(|i| format!("S{i}")).collect();
        let mut series = Vec::with_capacity(num_series);
        let (mut b_off, mut s_off) = (0usize, 0usize);
        for (i, &c) in counts.iter().enumerate() {
            let sz = &block_sizes[b_off..b_off + c];
            let n: usize = sz.iter().map(|&v| v as usize).sum();
            series.push(TaggedSeries {
                tag: &tags[i],
                samples: &samples[s_off..s_off + n],
                block_sizes: sz,
                ticks: ticks_vec.as_deref().map(|t| &t[s_off..s_off + n]),
                tolerance: None,
            });
            b_off += c;
            s_off += n;
        }
        let enc = encode_tagged_group(
            &series,
            time_unit,
            if snap { time_error } else { 0.0 },
            &params,
            residual_layout,
            flush,
            &[1],
            order,
        )
        .expect("encode_tagged_group must succeed on valid fuzz inputs");
        let dec =
            decode_group(&enc.group.payload).expect("decode_group must succeed on tagged payload");
        let table = dec
            .series
            .as_ref()
            .expect("tagged group must decode series");
        assert_eq!(table.tags.len(), num_series);
        assert_eq!(
            table.block_counts.iter().sum::<usize>(),
            dec.block_sizes.len()
        );
        assert_eq!(dec.values.len(), samples.len());
        assert_eq!(dec.time_unit, time_unit);
        let inputs: Vec<guarantees::SeriesIn<'_>> = series
            .iter()
            .map(|s| guarantees::SeriesIn {
                tag: s.tag,
                samples: s.samples,
                block_sizes: s.block_sizes,
                ticks: s.ticks,
            })
            .collect();
        let effective_error = if snap { time_error } else { 0.0 };
        if let Err(e) =
            guarantees::check_tagged(&enc.group.payload, &inputs, effective_error, &params)
        {
            panic!("tagged guarantee violated: {e}");
        }
        return;
    }

    let enc = encode_group(
        &samples,
        &block_sizes,
        ticks_vec.as_deref(),
        time_unit,
        time_error,
        snap,
        &params,
        residual_layout,
        flush,
        &[1],
        None,
    )
    .expect("encode_group must succeed on valid fuzz inputs");

    let dec = decode_group(&enc.payload).expect("decode_group must succeed on encoded payload");

    // Every documented guarantee, as `signewton.codec.verify` checks it (value and time error bounds,
    // fixed point), not only that the payload decodes.
    let packing = guarantees::Packing {
        layout: residual_layout,
        flush,
        levels: &[1],
    };
    if let Err(e) = guarantees::check_encode(
        &enc.payload,
        &samples,
        &block_sizes,
        ticks_vec.as_deref(),
        if snap { time_error } else { 0.0 },
        &params,
        &packing,
    ) {
        // SIGNEWTON_FUZZ_DUMP=1 cargo fuzz run ... <artifact> prints the case for triage.
        if std::env::var_os("SIGNEWTON_FUZZ_DUMP").is_some() {
            eprintln!("samples {samples:?}\nblock_sizes {block_sizes:?}\nticks {ticks_vec:?}");
            eprintln!(
                "bits {}..{} orders {:#x} noise {} target {} grids {} tol_step {} snap {snap} \
                 time_error {time_error}",
                params.min_bits,
                params.max_bits,
                params.orders_mask,
                params.noise_factor,
                params.target_bits,
                params.grids,
                params.tol_step
            );
        }
        panic!("guarantee violated: {e}");
    }

    assert_eq!(dec.block_sizes, block_sizes, "decoded block_sizes mismatch");
    assert_eq!(dec.values.len(), samples.len(), "decoded length mismatch");
    assert_eq!(dec.time_unit, time_unit, "decoded time_unit mismatch");

    for (idx, (&orig, &got)) in samples.iter().zip(dec.values.iter()).enumerate() {
        if orig.is_nan() {
            assert!(got.is_nan(), "sample {idx}: NaN was not preserved: {got:?}");
        } else if orig.is_infinite() {
            assert_eq!(
                got.to_bits(),
                orig.to_bits(),
                "sample {idx}: infinity sign/value not preserved: orig={orig:?}, got={got:?}"
            );
        } else {
            assert!(
                got.is_finite(),
                "sample {idx}: finite input {orig:?} decoded non-finite {got:?}"
            );
        }
    }

    // Verify per-block summary statistics are well-formed.
    assert_eq!(enc.block_min.len(), num_blocks);
    assert_eq!(enc.block_max.len(), num_blocks);
    assert_eq!(enc.block_mean.len(), num_blocks);
    let mut offset = 0usize;
    for (b, &sz) in block_sizes.iter().enumerate() {
        let block = &samples[offset..offset + sz as usize];
        offset += sz as usize;
        let has_finite = block.iter().any(|x| x.is_finite());
        if has_finite {
            assert!(enc.block_min[b].is_finite(), "block {b}: non-finite min");
            assert!(enc.block_max[b].is_finite(), "block {b}: non-finite max");
            assert!(enc.block_mean[b].is_finite(), "block {b}: non-finite mean");
            assert!(
                enc.block_min[b] <= enc.block_max[b],
                "block {b}: min {} > max {}",
                enc.block_min[b],
                enc.block_max[b]
            );
        } else {
            assert!(enc.block_min[b].is_nan(), "block {b}: expected NaN min");
            assert!(enc.block_max[b].is_nan(), "block {b}: expected NaN max");
            assert!(enc.block_mean[b].is_nan(), "block {b}: expected NaN mean");
        }
    }

    if let Some(ref input_ticks) = ticks_vec {
        let dec_times = dec.times.as_ref().expect("timed group must decode times");
        assert_eq!(dec_times.len(), input_ticks.len());
        for w in dec_times.windows(2) {
            assert!(
                w[0] <= w[1],
                "decoded timestamps decreased: {} > {}",
                w[0],
                w[1]
            );
        }
        if !snap || time_error == 0.0 {
            assert_eq!(dec_times, input_ticks, "exact timestamps mismatch");
        }
    } else {
        assert!(dec.times.is_none(), "untimed group must decode None times");
    }
});
