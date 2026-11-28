// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Garry Boyer
//! Pure-Rust core codec for `fluxcode` bounded-error float64 time-series compression.
//!
//! This crate has no Python or PyO3 dependencies so it can be embedded directly in Rust
//! applications or wrapped for Python (`fluxcode_rs`), C#, or other languages via FFI.

// Deliberate IEEE-754 NaN-rejecting guards: `!(x > y)` evaluates to `true` when either operand is
// NaN, matching Python's `not x > y` in numerical boundary checks.
#![allow(clippy::neg_cmp_op_on_partial_ord)]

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
pub mod time_blocks;
pub mod time_rounding;

/// Returns the linked libzstd version as `(major, minor, release)`.
pub fn zstd_version() -> (u32, u32, u32) {
    let version = zstd_safe::version_number();
    (version / 10000, version / 100 % 100, version % 100)
}
