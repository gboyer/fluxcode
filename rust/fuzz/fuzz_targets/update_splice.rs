// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Garry Boyer
//! libFuzzer target: binary-splicing updates (`update_group`, `update_time_blocks`,
//! `replace_time_blocks`) on both valid and mutated payloads.
//!
//! Builds a small valid timed or untimed block group from fuzzer bytes, then:
//! 1. Exercises valid `update_group`, `update_time_blocks`, and `replace_time_blocks` calls,
//!    asserting that the resulting payload always decodes and that every untouched block's
//!    decoded values and timestamps are bit-for-bit identical to before the splice.
//! 2. Mutates both the raw payload and the decompressed/recompressed body, feeding them to all
//!    three update APIs and asserting zero panics.

#![no_main]

use fluxcode_core::compress::ResidualLayout;
use fluxcode_core::decoder::decode_group;
use fluxcode_core::encoder::EncodeParams;
use fluxcode_core::format::{GROUP_FLAG_SERIES, HEADER_BYTES, SERIES_HEADER_BYTES};
use fluxcode_core::grids::{GRIDS_BINARY, GRIDS_DECIMAL, GRIDS_RATIONAL, NO_FLOOR_EXP};
use fluxcode_core::group::{encode_group, update_group};
use fluxcode_core::time_blocks::{encode_time_blocks, replace_time_blocks, update_time_blocks};
use libfuzzer_sys::fuzz_target;

const MAX_INIT_BLOCKS: usize = 6;
const MAX_BLOCK_SAMPLES: usize = 20;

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

    fn next_sample(&mut self) -> f64 {
        match self.next_u8() % 10 {
            0 => f64::NAN,
            1 => f64::INFINITY,
            2 => f64::NEG_INFINITY,
            3 => f64::MAX,
            4 => -0.0,
            _ => (self.next_u16() as i16 as f64) / 100.0,
        }
    }
}

fn make_params(cur: &mut ByteCursor<'_>) -> EncodeParams {
    let min_bits = (cur.next_u8() % 16) + 1;
    let max_bits = min_bits + (cur.next_u8() % (17 - min_bits));
    let orders_mask = (cur.next_u8() & 0x0F).max(1);
    let grids = match cur.next_u8() % 3 {
        0 => GRIDS_BINARY,
        1 => GRIDS_DECIMAL,
        _ => GRIDS_RATIONAL,
    };
    EncodeParams {
        min_bits,
        max_bits,
        orders_mask,
        noise_factor: 0.0,
        target_bits: 0.0,
        grids,
        tolerance_exp: NO_FLOOR_EXP,
        tol_step: 0.0,
    }
}

fn make_layout_and_flush(cur: &mut ByteCursor<'_>) -> (ResidualLayout, bool) {
    let b = cur.next_u8();
    let layout = if (b & 1) == 0 {
        ResidualLayout::Heuristic
    } else {
        ResidualLayout::Best
    };
    (layout, (b & 2) != 0)
}

fn slice_blocks<'a, T>(flat: &'a [T], block_sizes: &[i64]) -> Vec<&'a [T]> {
    let mut blocks = Vec::with_capacity(block_sizes.len());
    let mut offset = 0usize;
    for &sz in block_sizes {
        let len = sz as usize;
        blocks.push(&flat[offset..offset + len]);
        offset += len;
    }
    blocks
}

fn assert_values_bit_identical(a: &[f64], b: &[f64], ctx: &str) {
    assert_eq!(a.len(), b.len(), "{ctx}: block length mismatch");
    for (i, (&va, &vb)) in a.iter().zip(b.iter()).enumerate() {
        if va.is_nan() && vb.is_nan() {
            continue;
        }
        assert_eq!(
            va.to_bits(),
            vb.to_bits(),
            "{ctx}: sample {i} differed: {va:?} vs {vb:?}"
        );
    }
}

fn assert_untouched_blocks_identical(
    before_values: &[f64],
    before_times: Option<&[i64]>,
    before_sizes: &[i64],
    after_payload: &[u8],
    updated_indices: &[i64],
    ctx: &str,
) {
    let after = decode_group(after_payload).expect("updated payload must decode cleanly");
    let before_val_blocks = slice_blocks(before_values, before_sizes);
    let after_val_blocks = slice_blocks(&after.values, &after.block_sizes);
    let before_time_blocks = before_times.map(|t| slice_blocks(t, before_sizes));
    let after_time_blocks = after
        .times
        .as_deref()
        .map(|t| slice_blocks(t, &after.block_sizes));

    for b in 0..before_sizes.len() {
        if updated_indices.contains(&(b as i64)) {
            continue;
        }
        assert!(
            b < after_val_blocks.len(),
            "{ctx}: untouched block {b} missing after splice"
        );
        assert_values_bit_identical(
            before_val_blocks[b],
            after_val_blocks[b],
            &format!("{ctx} block {b} values"),
        );
        if let (Some(bt), Some(at)) = (&before_time_blocks, &after_time_blocks) {
            assert_eq!(
                bt[b], at[b],
                "{ctx}: untouched block {b} timestamps differed"
            );
        }
    }
}

fn mutate_and_recompress(payload: &[u8], cur: &mut ByteCursor<'_>) -> Option<Vec<u8>> {
    if payload.len() < HEADER_BYTES {
        return None;
    }
    let hdr_len = if (payload[1] & GROUP_FLAG_SERIES) != 0 {
        HEADER_BYTES + SERIES_HEADER_BYTES
    } else {
        HEADER_BYTES
    };
    if payload.len() < hdr_len {
        return None;
    }
    let mut header = payload[..hdr_len].to_vec();
    let frame = &payload[hdr_len..];
    let size = zstd_safe::get_frame_content_size(frame).ok()?? as usize;
    if size > 1 << 20 {
        return None;
    }
    let mut body = vec![0u8; size];
    let n = zstd_safe::decompress(&mut body, frame).ok()?;
    body.truncate(n);

    // Flip 1..=4 bytes in either the header or the uncompressed body.
    let flips = usize::from((cur.next_u8() % 4) + 1);
    for _ in 0..flips {
        let flip_header = (cur.next_u8() & 1) == 0 || body.is_empty();
        let mask = cur.next_u8().max(1);
        if flip_header {
            let idx = usize::from(cur.next_u8()) % hdr_len;
            header[idx] ^= mask;
        } else {
            let idx = usize::from(cur.next_u16()) % body.len();
            body[idx] ^= mask;
        }
    }

    let mut compressed = vec![0u8; zstd_safe::compress_bound(body.len())];
    let clen = zstd_safe::compress(&mut compressed, &body, 1).ok()?;
    let mut out = Vec::with_capacity(hdr_len + clen);
    out.extend_from_slice(&header);
    out.extend_from_slice(&compressed[..clen]);
    Some(out)
}

fuzz_target!(|data: &[u8]| {
    if data.len() < 24 {
        return;
    }

    let mut cur = ByteCursor::new(data);
    let init_params = make_params(&mut cur);
    let (init_layout, init_flush) = make_layout_and_flush(&mut cur);
    let mode_byte = cur.next_u8();
    let timed = (mode_byte & 1) != 0;
    let time_unit = ((mode_byte >> 1) % 4) + 1;

    let num_blocks = usize::from((cur.next_u8() % MAX_INIT_BLOCKS as u8) + 1);
    let start_time = (cur.next_u16() as i16 as i64) * 1000;
    let block_duration = i64::from((cur.next_u8() % 100) + 10);

    let (init_payload, init_dec) = if !timed {
        let mut block_sizes = Vec::with_capacity(num_blocks);
        let mut samples = Vec::new();
        for _ in 0..num_blocks {
            let sz = usize::from(cur.next_u8()) % (MAX_BLOCK_SAMPLES + 1);
            block_sizes.push(sz as i64);
            for _ in 0..sz {
                samples.push(cur.next_sample());
            }
        }
        let enc = encode_group(
            &samples,
            &block_sizes,
            None,
            0,
            0.0,
            false,
            &init_params,
            init_layout,
            init_flush,
            &[1],
            None,
        )
        .expect("initial untimed encode_group must succeed");
        let dec = decode_group(&enc.payload).expect("initial untimed decode_group must succeed");
        (enc.payload, dec)
    } else {
        let mut samples = Vec::new();
        let mut ticks = Vec::new();
        for b in 0..num_blocks {
            let sz = usize::from(cur.next_u8()) % (MAX_BLOCK_SAMPLES + 1);
            let block_start = start_time + (b as i64) * block_duration;
            let mut offsets: Vec<i64> = (0..sz)
                .map(|_| i64::from(cur.next_u8()) % block_duration)
                .collect();
            offsets.sort_unstable();
            for off in offsets {
                ticks.push(block_start + off);
                samples.push(cur.next_sample());
            }
        }
        let init_time_error = if (mode_byte & 8) != 0 { 2.0 } else { 0.0 };
        let init_tag = if (mode_byte & 16) != 0 {
            Some("S0")
        } else {
            None
        };
        let enc = encode_time_blocks(
            &samples,
            &ticks,
            start_time,
            block_duration,
            time_unit,
            init_time_error,
            &init_params,
            init_layout,
            init_flush,
            &[1],
            init_tag,
        )
        .expect("initial encode_time_blocks must succeed");
        let dec = decode_group(&enc.payload).expect("initial timed decode_group must succeed");
        (enc.payload, dec)
    };

    let upd_params = make_params(&mut cur);
    let (upd_layout, upd_flush) = make_layout_and_flush(&mut cur);

    // 1. Valid `update_group` splice (works for both untimed and timed groups).
    {
        let max_target_block = init_dec.block_sizes.len() + 2;
        let mask = cur.next_u8();
        let mut indices = Vec::new();
        for b in 0..max_target_block.min(8) {
            if (mask & (1u8 << b)) != 0 {
                indices.push(b as i64);
            }
        }
        let mut new_sizes = Vec::with_capacity(indices.len());
        let mut new_samples = Vec::new();
        let mut new_ticks = Vec::new();
        for &idx in &indices {
            let sz = usize::from(cur.next_u8()) % (MAX_BLOCK_SAMPLES + 1);
            new_sizes.push(sz as i64);
            if timed {
                let block_start = start_time + idx * block_duration;
                let mut offsets: Vec<i64> = (0..sz)
                    .map(|_| i64::from(cur.next_u8()) % block_duration)
                    .collect();
                offsets.sort_unstable();
                for off in offsets {
                    new_ticks.push(block_start + off);
                    new_samples.push(cur.next_sample());
                }
            } else {
                for _ in 0..sz {
                    new_samples.push(cur.next_sample());
                }
            }
        }

        let res = update_group(
            &init_payload,
            &indices,
            &new_samples,
            &new_sizes,
            if timed { Some(&new_ticks) } else { None },
            0.0,
            &upd_params,
            upd_layout,
            upd_flush,
            &[1],
        );
        if let Ok(updated) = res {
            assert_untouched_blocks_identical(
                &init_dec.values,
                init_dec.times.as_deref(),
                &init_dec.block_sizes,
                &updated.payload,
                &updated.indices,
                "update_group",
            );
        }
    }

    // 2. Valid `update_time_blocks` and `replace_time_blocks` (timed groups).
    if timed {
        let span_blocks = (init_dec.block_sizes.len() + 2) as i64;
        let total_span = span_blocks * block_duration;

        // 2a. `update_time_blocks`: upserts + sorted disjoint delete ranges.
        let n_upserts = usize::from(cur.next_u8() % 16);
        let mut upsert_ticks: Vec<i64> = (0..n_upserts)
            .map(|_| start_time + (i64::from(cur.next_u16()) % total_span))
            .collect();
        upsert_ticks.sort_unstable();
        upsert_ticks.dedup();
        let upsert_samples: Vec<f64> = (0..upsert_ticks.len()).map(|_| cur.next_sample()).collect();

        let n_ranges = usize::from(cur.next_u8() % 3);
        let mut raw_points: Vec<i64> = (0..n_ranges * 2)
            .map(|_| start_time + (i64::from(cur.next_u16()) % total_span))
            .collect();
        raw_points.sort_unstable();
        let mut delete_ranges = Vec::new();
        let (pairs, _) = raw_points.as_chunks::<2>();
        for pair in pairs {
            if pair[0] < pair[1] {
                delete_ranges.push((pair[0], pair[1]));
            }
        }

        let updated = update_time_blocks(
            &init_payload,
            &upsert_samples,
            &upsert_ticks,
            start_time,
            block_duration,
            &delete_ranges,
            0.0,
            &upd_params,
            upd_layout,
            upd_flush,
            &[1],
        )
        .expect("valid update_time_blocks must succeed");
        assert_untouched_blocks_identical(
            &init_dec.values,
            init_dec.times.as_deref(),
            &init_dec.block_sizes,
            &updated.payload,
            &updated.indices,
            "update_time_blocks",
        );

        // 2b. `replace_time_blocks`: replace a subset of declared blocks.
        let mask = cur.next_u8();
        let mut rep_indices = Vec::new();
        for b in 0..(init_dec.block_sizes.len() + 2).min(8) {
            if (mask & (1u8 << b)) != 0 {
                rep_indices.push(b as i64);
            }
        }
        let mut rep_ticks = Vec::new();
        let mut rep_samples = Vec::new();
        for &idx in &rep_indices {
            let sz = usize::from(cur.next_u8()) % (MAX_BLOCK_SAMPLES + 1);
            let block_start = start_time + idx * block_duration;
            let mut offsets: Vec<i64> = (0..sz)
                .map(|_| i64::from(cur.next_u8()) % block_duration)
                .collect();
            offsets.sort_unstable();
            for off in offsets {
                rep_ticks.push(block_start + off);
                rep_samples.push(cur.next_sample());
            }
        }
        let rep_time_error = if (cur.next_u8() & 1) != 0 { 2.0 } else { 0.0 };
        let replaced = replace_time_blocks(
            &init_payload,
            &rep_indices,
            &rep_samples,
            &rep_ticks,
            start_time,
            block_duration,
            rep_time_error,
            &upd_params,
            upd_layout,
            upd_flush,
            &[1],
        )
        .expect("valid replace_time_blocks must succeed");
        assert_untouched_blocks_identical(
            &init_dec.values,
            init_dec.times.as_deref(),
            &init_dec.block_sizes,
            &replaced.payload,
            &replaced.indices,
            "replace_time_blocks",
        );
    }

    // 3. Mutated raw and recompressed payloads must never panic in any splice API.
    let mut raw_mutated = init_payload.clone();
    if !raw_mutated.is_empty() {
        let idx = usize::from(cur.next_u16()) % raw_mutated.len();
        raw_mutated[idx] ^= cur.next_u8().max(1);
    }
    let recompressed_mutated = mutate_and_recompress(&init_payload, &mut cur);

    let single_tick = [start_time];
    let bad_ticks = if timed {
        Some(single_tick.as_slice())
    } else {
        None
    };

    for bad_payload in [Some(raw_mutated), recompressed_mutated]
        .into_iter()
        .flatten()
    {
        let _ = update_group(
            &bad_payload,
            &[0],
            &[1.0],
            &[1],
            bad_ticks,
            0.0,
            &upd_params,
            upd_layout,
            upd_flush,
            &[1],
        );
        let _ = update_time_blocks(
            &bad_payload,
            &[1.0],
            &[start_time],
            start_time,
            block_duration,
            &[(start_time, start_time + block_duration)],
            0.0,
            &upd_params,
            upd_layout,
            upd_flush,
            &[1],
        );
        let _ = replace_time_blocks(
            &bad_payload,
            &[0],
            &[1.0],
            &[start_time],
            start_time,
            block_duration,
            0.0,
            &upd_params,
            upd_layout,
            upd_flush,
            &[1],
        );
    }
});
