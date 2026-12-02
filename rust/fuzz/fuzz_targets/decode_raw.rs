// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Garry Boyer
//! libFuzzer target: decode arbitrary raw byte slices.
//!
//! Exercises header parsing, zstd frame validation/decompression, body layout bounds,
//! metadata validation, SIMD residual unpacking, escape restoration, and time decoding.
//! Must never panic on any input, and whenever decoding succeeds, asserts structural
//! invariants and bit-for-bit determinism across repeated decodes.

#![no_main]

use signewton_codec::decoder::decode_group;
use signewton_codec::format::parse_header;
use libfuzzer_sys::fuzz_target;

fuzz_target!(|data: &[u8]| {
    let Ok(decoded) = decode_group(data) else {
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
    let header = parse_header(data).expect("header must parse when decode_group succeeded");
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

    // 4. Determinism: decoding a second time produces identical results bit-for-bit.
    let decoded2 = decode_group(data).expect("second decode_group must also succeed");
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
