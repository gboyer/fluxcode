// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Garry Boyer
//! Pure-Rust core codec for `signewton.codec` bounded-error float64 time-series compression.
//!
//! This crate has no Python or PyO3 dependencies so it can be embedded directly in Rust
//! applications or wrapped for Python (`signewton_rs`), C#, or other languages via FFI.

// Deliberate IEEE-754 NaN-rejecting guards: `!(x > y)` evaluates to `true` when either operand is
// NaN, matching Python's `not x > y` in numerical boundary checks.
#![allow(clippy::neg_cmp_op_on_partial_ord)]

pub mod api;
pub mod basic_stats;
pub mod bitpacking;
pub mod body;
pub mod compress;
pub mod decoder;
pub mod encoder;
pub mod escapes;
pub mod extreme_magnitudes;
pub mod format;
pub mod grids;
pub mod group;
pub mod noise;
pub mod planes;
pub mod rational;
pub mod time;
pub mod time_rounding;

pub use api::{
    check_absolute_tolerance, concat, contiguous_ranges, decode_group, encode_blocks, encode_group,
    encode_tagged, slice_blocks, split_tagged, time_block_sizes, update, upsert, BlockReplacement,
    BlockSizing, DecodedGroup, DiffOrders, Effort, EffortPolicy, EncodeOptions, EncodedGroup,
    FluxError, Grids, Params, SeriesInput, SeriesOrder, SeriesView, SplitOptions, TaggedOptions,
    TimeBlockSizing, TimeUnit, UpdateOptions, UpdatedGroup, UpsertOptions, DEFAULT_EFFORT,
    DEFAULT_NOISE_FLOOR_SIGMA, DEFAULT_PREFERRED_DURATIONS_SECS, MAX_EFFORT, MAX_TIME_ERROR,
    MIN_EFFORT, MIN_TARGET_BITS,
};

/// Returns the linked libzstd version as `(major, minor, release)`.
pub fn zstd_version() -> (u32, u32, u32) {
    let version = zstd_safe::version_number();
    (version / 10000, version / 100 % 100, version % 100)
}
