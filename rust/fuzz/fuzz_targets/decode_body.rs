// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Garry Boyer
//! libFuzzer target: decode arbitrary headers paired with zstd-compressed arbitrary bodies.
//!
//! Treats the first 8 bytes as the uncompressed block-group header and compresses the remaining
//! bytes into a valid zstd frame before calling `decode_group`. This lets libFuzzer bypass zstd
//! framing and hammer header parsing, body layout validation, metadata checks, SIMD unpacking,
//! escape decoding, and timestamp expansion directly. Must never panic on any input, and whenever
//! decoding succeeds, asserts structural invariants and bit-for-bit determinism.

#![no_main]

use signewton_codec::decoder::decode_group;
use signewton_codec::format::{parse_header, GROUP_FLAG_SERIES, HEADER_BYTES, SERIES_HEADER_BYTES};
use libfuzzer_sys::fuzz_target;

fuzz_target!(|data: &[u8]| {
    if data.len() < HEADER_BYTES {
        return;
    }

    let hdr_len = if (data[1] & GROUP_FLAG_SERIES) != 0 {
        HEADER_BYTES + SERIES_HEADER_BYTES
    } else {
        HEADER_BYTES
    };
    if data.len() < hdr_len {
        return;
    }

    let header_bytes = &data[..hdr_len];
    let body = &data[hdr_len..];

    let mut compressed = vec![0u8; zstd_safe::compress_bound(body.len())];
    let Ok(compressed_len) = zstd_safe::compress(&mut compressed, body, 1) else {
        return;
    };

    let mut payload = Vec::with_capacity(hdr_len + compressed_len);
    payload.extend_from_slice(header_bytes);
    payload.extend_from_slice(&compressed[..compressed_len]);

    let Ok(decoded) = decode_group(&payload) else {
        return;
    };

    // 1. Non-negative block sizes summing to `values.len()`.
    assert!(
        decoded.block_sizes.iter().all(|&s| s >= 0),
        "decoded negative block size"
    );
    let total_from_blocks: usize = decoded.block_sizes.iter().map(|&s| s as usize).sum();
    assert_eq!(
        total_from_blocks,
        decoded.values.len(),
        "block_sizes sum does not match values.len()"
    );

    // 2. Counts match the 8-byte header.
    let header = parse_header(&payload).expect("header must parse when decode_group succeeded");
    assert_eq!(
        decoded.values.len(),
        header.num_samples,
        "decoded values.len() does not match header.num_samples"
    );
    assert_eq!(
        decoded.block_sizes.len(),
        header.num_blocks,
        "decoded block_sizes.len() does not match header.num_blocks"
    );

    // 3. Time-axis consistency.
    if let Some(ref times) = decoded.times {
        assert_eq!(
            times.len(),
            decoded.values.len(),
            "decoded times.len() does not match values.len()"
        );
        assert_ne!(decoded.time_unit, 0, "timed group decoded time_unit == 0");
    } else {
        assert_eq!(decoded.time_unit, 0, "untimed group decoded time_unit != 0");
    }

    // 3b. Series table consistency.
    if header.num_series > 0 {
        let table = decoded
            .series
            .as_ref()
            .expect("tagged group must decode series table");
        assert_eq!(table.tags.len(), header.num_series);
        assert_eq!(table.block_counts.len(), header.num_series);
        assert_eq!(
            table.block_counts.iter().sum::<usize>(),
            decoded.block_sizes.len()
        );
    } else {
        assert!(decoded.series.is_none());
    }

    // 4. Determinism: decoding a second time produces identical results bit-for-bit.
    let decoded2 = decode_group(&payload).expect("second decode_group must also succeed");
    assert_eq!(decoded.series, decoded2.series);
    assert_eq!(decoded.block_sizes, decoded2.block_sizes);
    assert_eq!(decoded.times, decoded2.times);
    assert_eq!(decoded.time_unit, decoded2.time_unit);
    assert_eq!(decoded.values.len(), decoded2.values.len());
    for (i, (&a, &b)) in decoded
        .values
        .iter()
        .zip(decoded2.values.iter())
        .enumerate()
    {
        assert_eq!(
            a.to_bits(),
            b.to_bits(),
            "non-deterministic decode at sample {i}: {a:?} vs {b:?}"
        );
    }
});
