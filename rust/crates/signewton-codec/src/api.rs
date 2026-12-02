// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Garry Boyer
//! Ergonomic, idiomatic Rust SDK facade for `signewton_codec`.
//!
//! This module is the single source of truth for compression-effort policy, epoch-aligned
//! time-block sizing, contiguous range detection, delete-range normalization, and high-level
//! group operations. `signewton_rs` (Python/PyO3) delegates decoding, container operations, effort
//! policy, sizing, contiguous ranges, and delete-range normalization to this module, while
//! external Rust and FFI consumers can build directly on the typed crate-root API.

use std::ops::BitOr;
use std::time::Duration;

use crate::compress::ResidualLayout;
use crate::decoder::{self, DecodeError};
use crate::encoder::EncodeParams;
use crate::format::{parse_header, MAX_BLOCKS, MAX_BLOCK_LEN};
use crate::grids::{
    tolerance_exponent, tolerance_step, GRIDS_BINARY, GRIDS_DECIMAL, GRIDS_RATIONAL, NO_FLOOR_EXP,
};
use crate::group::{self, TaggedSeries};
use crate::time::INT64_MIN;
use crate::time_rounding::decrease_error_message;

// Re-export core result and enum types so crate-root users need only `use signewton_codec::*;`.
pub use crate::decoder::DecodedGroup;
pub use crate::group::{EncodedGroup, SeriesOrder, UpdatedGroup};

/// Error returned by `signewton_codec` encoding, decoding, and container operations.
pub type FluxError = DecodeError;

/// Minimum allowed soft per-block-group bit target per sample (`6.0`).
pub const MIN_TARGET_BITS: f64 = 6.0;

/// Default white-noise floor multiplier (`0.25`).
pub const DEFAULT_NOISE_FLOOR_SIGMA: f64 = 0.25;

/// Largest allowed `Params::time_error` (`0.5`).
pub const MAX_TIME_ERROR: f64 = 0.5;

/// Minimum compression effort level (`1`, fastest).
pub const MIN_EFFORT: u8 = 1;

/// Maximum compression effort level (`9`, smallest).
pub const MAX_EFFORT: u8 = 9;

/// Default compression effort level (`4`).
pub const DEFAULT_EFFORT: u8 = 4;

/// Default epoch-aligned duration ladder in seconds: 1s, 5s, 15s, 1m, 5m, 15m, 1h, 6h, 1D.
pub const DEFAULT_PREFERRED_DURATIONS_SECS: &[u64] =
    &[1, 5, 15, 60, 5 * 60, 15 * 60, 3_600, 6 * 3_600, 86_400];

// ======================================================================================
// Grids, DiffOrders, Params
// ======================================================================================

/// Quantization grid capability levels (each level adds grids to the previous).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum Grids {
    /// Power-of-two steps `2^e` only.
    Binary,
    /// Power-of-two and exact decimal steps `10^p`.
    Decimal,
    /// Power-of-two, decimal, and scaled rational steps `(N / D) * 2^e` or `10^p` (default).
    #[default]
    Rational,
}

impl Grids {
    /// Returns the internal wire/encoder code for this grid mode (`0`, `1`, or `2`).
    pub const fn to_code(self) -> u8 {
        match self {
            Grids::Binary => GRIDS_BINARY,
            Grids::Decimal => GRIDS_DECIMAL,
            Grids::Rational => GRIDS_RATIONAL,
        }
    }

    /// Converts an internal grid code (`0`, `1`, or `2`) into a [`Grids`] variant.
    pub fn from_code(code: u8) -> Result<Self, FluxError> {
        match code {
            GRIDS_BINARY => Ok(Grids::Binary),
            GRIDS_DECIMAL => Ok(Grids::Decimal),
            GRIDS_RATIONAL => Ok(Grids::Rational),
            _ => Err(FluxError::InvalidFormat(format!(
                "grids code must be 0, 1, or 2, got {code}"
            ))),
        }
    }

    /// Parses `"binary"`, `"decimal"`, or `"rational"`.
    pub fn parse(name: &str) -> Result<Self, FluxError> {
        match name {
            "binary" => Ok(Grids::Binary),
            "decimal" => Ok(Grids::Decimal),
            "rational" => Ok(Grids::Rational),
            _ => Err(FluxError::InvalidFormat(format!(
                "grids must be one of 'binary', 'decimal', 'rational', got {name:?}"
            ))),
        }
    }
}

/// Non-empty bitmask of allowed predictor difference orders (subset of `{0, 1, 2, 3}`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct DiffOrders(u8);

impl DiffOrders {
    /// Order 0 (no differencing; direct quantized values).
    pub const ORDER_0: Self = Self(1 << 0);
    /// Order 1 (first differences).
    pub const ORDER_1: Self = Self(1 << 1);
    /// Order 2 (second differences).
    pub const ORDER_2: Self = Self(1 << 2);
    /// Order 3 (third differences).
    pub const ORDER_3: Self = Self(1 << 3);
    /// All predictor orders `{0, 1, 2, 3}` (default).
    pub const ALL: Self = Self(0b1111);

    /// Constructs a [`DiffOrders`] from a 4-bit mask (`0x01..=0x0F`).
    pub fn from_mask(mask: u8) -> Result<Self, FluxError> {
        if mask == 0 || (mask & !0x0F) != 0 {
            return Err(FluxError::InvalidFormat(format!(
                "diff_orders must be a non-empty subset of {{0, 1, 2, 3}}, got mask {mask:#x}"
            )));
        }
        Ok(Self(mask))
    }

    /// Constructs a [`DiffOrders`] from a non-empty slice of orders in `0..=3`.
    pub fn from_orders(orders: &[u8]) -> Result<Self, FluxError> {
        if orders.is_empty() {
            return Err(FluxError::InvalidFormat(
                "diff_orders must be a non-empty subset of {0, 1, 2, 3}".to_string(),
            ));
        }
        let mut mask = 0u8;
        for &order in orders {
            if order > 3 {
                return Err(FluxError::InvalidFormat(format!(
                    "diff_orders must be a non-empty subset of {{0, 1, 2, 3}}, got {order}"
                )));
            }
            mask |= 1u8 << order;
        }
        Ok(Self(mask))
    }

    /// Returns the 4-bit mask of enabled orders.
    pub const fn mask(self) -> u8 {
        self.0
    }

    /// Returns `true` if `order` (`0..=3`) is enabled.
    pub const fn contains(self, order: u8) -> bool {
        order <= 3 && (self.0 & (1u8 << order)) != 0
    }
}

impl Default for DiffOrders {
    fn default() -> Self {
        Self::ALL
    }
}

impl BitOr for DiffOrders {
    type Output = Self;

    fn bitor(self, rhs: Self) -> Self::Output {
        Self(self.0 | rhs.0)
    }
}

/// Scale-free encoder configuration parameters.
///
/// Decoders do not require `Params` because block groups are self-describing.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Params {
    /// Hard lower bound on precision (coarsest step across the range, `1..=16`, default `6`).
    pub min_quantize_bits: u8,
    /// Hard upper bound on precision (finest step across the range, `min..=16`, default `16`).
    pub max_quantize_bits: u8,
    /// Non-empty subset of `{0, 1, 2, 3}` specifying predictor difference orders (default all).
    pub diff_orders: DiffOrders,
    /// White-noise floor multiplier `f` (finite `>= 0.0`; `0.0` disables; default `0.25`).
    pub noise_floor_sigma: f64,
    /// Optional soft per-block-group bit target per sample (finite `>= 6.0` when `Some`).
    pub target_bits_per_sample: Option<f64>,
    /// Allowed quantization grids (default [`Grids::Rational`]).
    pub grids: Grids,
    /// Maximum timestamp movement as a share of an interval (finite `0.0..=0.5`, default `0.0`).
    pub time_error: f64,
}

impl Default for Params {
    fn default() -> Self {
        Self {
            min_quantize_bits: 6,
            max_quantize_bits: 16,
            diff_orders: DiffOrders::ALL,
            noise_floor_sigma: DEFAULT_NOISE_FLOOR_SIGMA,
            target_bits_per_sample: None,
            grids: Grids::Rational,
            time_error: 0.0,
        }
    }
}

impl Params {
    /// Sets `min_quantize_bits` and `max_quantize_bits`.
    pub const fn with_quantize_bits(mut self, min_bits: u8, max_bits: u8) -> Self {
        self.min_quantize_bits = min_bits;
        self.max_quantize_bits = max_bits;
        self
    }

    /// Sets `diff_orders`.
    pub const fn with_diff_orders(mut self, diff_orders: DiffOrders) -> Self {
        self.diff_orders = diff_orders;
        self
    }

    /// Sets `noise_floor_sigma`.
    pub const fn with_noise_floor_sigma(mut self, noise_floor_sigma: f64) -> Self {
        self.noise_floor_sigma = noise_floor_sigma;
        self
    }

    /// Sets `target_bits_per_sample`.
    pub const fn with_target_bits_per_sample(mut self, target: Option<f64>) -> Self {
        self.target_bits_per_sample = target;
        self
    }

    /// Sets `grids`.
    pub const fn with_grids(mut self, grids: Grids) -> Self {
        self.grids = grids;
        self
    }

    /// Sets `time_error`.
    pub const fn with_time_error(mut self, time_error: f64) -> Self {
        self.time_error = time_error;
        self
    }

    /// Validates all parameter domains and invariants.
    pub fn validate(&self) -> Result<(), FluxError> {
        if !(1 <= self.min_quantize_bits
            && self.min_quantize_bits <= self.max_quantize_bits
            && self.max_quantize_bits <= 16)
        {
            return Err(FluxError::InvalidFormat(format!(
                "need 1 <= min_quantize_bits <= max_quantize_bits <= 16, got {}, {}",
                self.min_quantize_bits, self.max_quantize_bits
            )));
        }
        DiffOrders::from_mask(self.diff_orders.mask())?;
        if !(self.noise_floor_sigma.is_finite() && self.noise_floor_sigma >= 0.0) {
            return Err(FluxError::InvalidFormat(format!(
                "noise_floor_sigma must be a finite number >= 0, got {}",
                self.noise_floor_sigma
            )));
        }
        if let Some(target) = self.target_bits_per_sample {
            if !(target.is_finite() && target >= MIN_TARGET_BITS) {
                return Err(FluxError::InvalidFormat(format!(
                    "target_bits_per_sample must be None or a finite number >= {MIN_TARGET_BITS}, got {target}"
                )));
            }
        }
        if !(self.time_error.is_finite() && (0.0..=MAX_TIME_ERROR).contains(&self.time_error)) {
            return Err(FluxError::InvalidFormat(format!(
                "time_error must be a number from 0 to {MAX_TIME_ERROR}, got {}",
                self.time_error
            )));
        }
        Ok(())
    }

    /// Validates `self` and `absolute_tolerance` and converts into low-level [`EncodeParams`].
    pub fn to_encode_params(&self, absolute_tolerance: f64) -> Result<EncodeParams, FluxError> {
        self.validate()?;
        let tol = check_absolute_tolerance(absolute_tolerance)?;
        Ok(EncodeParams {
            min_bits: self.min_quantize_bits,
            max_bits: self.max_quantize_bits,
            orders_mask: self.diff_orders.mask(),
            noise_factor: self.noise_floor_sigma,
            target_bits: self.target_bits_per_sample.unwrap_or(0.0),
            grids: self.grids.to_code(),
            tolerance_exp: tolerance_exponent(tol),
            tol_step: tolerance_step(tol),
        })
    }
}

/// Validates a non-negative finite `absolute_tolerance` value.
pub fn check_absolute_tolerance(absolute_tolerance: f64) -> Result<f64, FluxError> {
    if !(absolute_tolerance.is_finite() && absolute_tolerance >= 0.0) {
        return Err(FluxError::InvalidFormat(format!(
            "absolute_tolerance must be a finite number >= 0, got {absolute_tolerance}"
        )));
    }
    Ok(absolute_tolerance)
}

// ======================================================================================
// Effort & compression policy
// ======================================================================================

/// Concrete compression policy resolved from an [`Effort`] level.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EffortPolicy {
    /// Residual layout strategy (`Heuristic` or `Best`).
    pub layout: ResidualLayout,
    /// Whether to flush zstd blocks at metadata and dense plane boundaries.
    pub flush: bool,
    /// Candidate zstd compression levels to evaluate (keeping the smallest output).
    pub zstd_levels: &'static [i32],
}

/// Validated compression effort level (`1..=9`, default `4`).
///
/// Effort never changes decoded values; it only trades encoding CPU time for smaller frames.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Effort(u8);

impl Effort {
    /// Fastest effort level (`1`).
    pub const FASTEST: Self = Self(MIN_EFFORT);
    /// Default effort level (`4`).
    pub const DEFAULT: Self = Self(DEFAULT_EFFORT);
    /// Highest compression effort level (`9`).
    pub const MAX: Self = Self(MAX_EFFORT);

    /// Constructs a validated [`Effort`] in `1..=9`.
    pub fn new(level: u8) -> Result<Self, FluxError> {
        if !(MIN_EFFORT..=MAX_EFFORT).contains(&level) {
            return Err(FluxError::InvalidFormat(format!(
                "effort must be an integer from {MIN_EFFORT} to {MAX_EFFORT}, got {level}"
            )));
        }
        Ok(Self(level))
    }

    /// Returns the numeric effort level (`1..=9`).
    pub const fn level(self) -> u8 {
        self.0
    }

    /// Resolves this effort level into its [`EffortPolicy`].
    pub const fn policy(self) -> EffortPolicy {
        match self.0 {
            1 => EffortPolicy {
                layout: ResidualLayout::Heuristic,
                flush: true,
                zstd_levels: &[1],
            },
            2 => EffortPolicy {
                layout: ResidualLayout::Heuristic,
                flush: true,
                zstd_levels: &[3],
            },
            3..=4 => EffortPolicy {
                layout: ResidualLayout::Best,
                flush: true,
                zstd_levels: &[3],
            },
            5..=8 => EffortPolicy {
                layout: ResidualLayout::PerSeries,
                flush: true,
                zstd_levels: &[3],
            },
            _ => EffortPolicy {
                layout: ResidualLayout::BestPerSeries,
                flush: true,
                zstd_levels: &[3, 9],
            },
        }
    }

    /// Returns the residual layout policy for this effort level.
    pub const fn layout(self) -> ResidualLayout {
        self.policy().layout
    }

    /// Returns whether plane-level zstd flushing is enabled for this effort level.
    pub const fn flush(self) -> bool {
        self.policy().flush
    }

    /// Returns the candidate zstd levels for this effort level.
    pub const fn zstd_levels(self) -> &'static [i32] {
        self.policy().zstd_levels
    }
}

impl Default for Effort {
    fn default() -> Self {
        Self::DEFAULT
    }
}

impl TryFrom<u8> for Effort {
    type Error = FluxError;

    fn try_from(value: u8) -> Result<Self, Self::Error> {
        Self::new(value)
    }
}

// ======================================================================================
// TimeUnit
// ======================================================================================

/// Resolution of integer timestamps: seconds, milliseconds, microseconds, or nanoseconds.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum TimeUnit {
    /// Whole seconds (`"s"`, wire code `1`).
    Seconds = 1,
    /// Milliseconds (`"ms"`, wire code `2`).
    Millis = 2,
    /// Microseconds (`"us"`, wire code `3`).
    Micros = 3,
    /// Nanoseconds (`"ns"`, wire code `4`).
    Nanos = 4,
}

impl TimeUnit {
    /// Returns the wire-format time unit code (`1..=4`).
    pub const fn to_code(self) -> u8 {
        self as u8
    }

    /// Converts a non-zero wire-format time unit code (`1..=4`) into a [`TimeUnit`].
    pub fn from_code(code: u8) -> Result<Self, FluxError> {
        match code {
            1 => Ok(TimeUnit::Seconds),
            2 => Ok(TimeUnit::Millis),
            3 => Ok(TimeUnit::Micros),
            4 => Ok(TimeUnit::Nanos),
            _ => Err(FluxError::InvalidFormat(format!(
                "invalid time_unit code {code} (expected 1..=4)"
            ))),
        }
    }

    /// Converts a header time unit code (`0` -> `None`, `1..=4` -> `Some(unit)`).
    pub fn from_optional_code(code: u8) -> Result<Option<Self>, FluxError> {
        if code == 0 {
            Ok(None)
        } else {
            Self::from_code(code).map(Some)
        }
    }

    /// Returns the canonical unit string (`"s"`, `"ms"`, `"us"`, or `"ns"`).
    pub const fn as_str(self) -> &'static str {
        match self {
            TimeUnit::Seconds => "s",
            TimeUnit::Millis => "ms",
            TimeUnit::Micros => "us",
            TimeUnit::Nanos => "ns",
        }
    }

    /// Parses `"s"`, `"ms"`, `"us"`, or `"ns"`.
    pub fn parse(name: &str) -> Result<Self, FluxError> {
        match name {
            "s" => Ok(TimeUnit::Seconds),
            "ms" => Ok(TimeUnit::Millis),
            "us" => Ok(TimeUnit::Micros),
            "ns" => Ok(TimeUnit::Nanos),
            _ => Err(FluxError::InvalidFormat(format!(
                "time_unit must be one of 's', 'ms', 'us', 'ns', got {name:?}"
            ))),
        }
    }

    /// Returns the number of ticks in one second (`1`, `1_000`, `1_000_000`, or `1_000_000_000`).
    pub const fn ticks_per_second(self) -> i64 {
        match self {
            TimeUnit::Seconds => 1,
            TimeUnit::Millis => 1_000,
            TimeUnit::Micros => 1_000_000,
            TimeUnit::Nanos => 1_000_000_000,
        }
    }

    /// Returns the number of nanoseconds in one tick (`1_000_000_000`, `1_000_000`, `1_000`, `1`).
    pub const fn nanos_per_tick(self) -> i64 {
        match self {
            TimeUnit::Seconds => 1_000_000_000,
            TimeUnit::Millis => 1_000_000,
            TimeUnit::Micros => 1_000,
            TimeUnit::Nanos => 1,
        }
    }

    /// Converts an exact number of seconds into ticks in this unit, returning `None` on overflow.
    pub const fn seconds_to_ticks(self, seconds: i64) -> Option<i64> {
        seconds.checked_mul(self.ticks_per_second())
    }

    /// Converts a [`Duration`] into an exact `i64` tick count in this unit.
    ///
    /// Returns an error if the duration is not an exact whole number of ticks in `self` or
    /// overflows `i64`.
    pub fn duration_to_ticks(self, duration: Duration) -> Result<i64, FluxError> {
        let nanos = duration.as_nanos();
        let scale = self.nanos_per_tick() as u128;
        if !nanos.is_multiple_of(scale) {
            return Err(FluxError::InvalidFormat(format!(
                "duration {duration:?} isn't a whole number of {}",
                self.as_str()
            )));
        }
        let ticks = nanos / scale;
        i64::try_from(ticks).map_err(|_| {
            FluxError::InvalidFormat(format!("duration {duration:?} doesn't fit int64 ticks"))
        })
    }
}

impl From<TimeUnit> for u8 {
    fn from(unit: TimeUnit) -> Self {
        unit.to_code()
    }
}

impl TryFrom<u8> for TimeUnit {
    type Error = FluxError;

    fn try_from(code: u8) -> Result<Self, Self::Error> {
        Self::from_code(code)
    }
}

// ======================================================================================
// BlockSizing, TimeBlockSizing, time_block_sizes, contiguous_ranges
// ======================================================================================

/// Configuration for epoch-aligned automatic time-block sizing.
///
/// Picks a single epoch-aligned duration `D` from `preferred_durations` whose non-empty buckets
/// have a median sample count closest (by log-ratio distance `|ln(median / preferred_size)|`) to
/// `preferred_size`, subject to every bucket having at most `max_block_len` samples. If even the
/// smallest preferred duration exceeds `max_block_len`, that duration is repeatedly halved in
/// integer ticks (`dur /= 2`) until every bucket fits, falling back to `max_block_len` splits
/// only when more than `max_block_len` samples share a single tick.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TimeBlockSizing {
    /// Target sample count per block (default `1000`, must be `>= 1`).
    pub preferred_size: usize,
    /// Non-empty candidate durations (default `1s, 5s, 15s, 1m, 5m, 15m, 1h, 6h, 1D`).
    pub preferred_durations: Vec<Duration>,
    /// Maximum samples allowed per block (`1..=65535`, default `65535`).
    pub max_block_len: usize,
}

impl Default for TimeBlockSizing {
    fn default() -> Self {
        Self {
            preferred_size: 1000,
            preferred_durations: DEFAULT_PREFERRED_DURATIONS_SECS
                .iter()
                .map(|&s| Duration::from_secs(s))
                .collect(),
            max_block_len: MAX_BLOCK_LEN,
        }
    }
}

impl TimeBlockSizing {
    /// Sets `preferred_size`.
    pub fn with_preferred_size(mut self, preferred_size: usize) -> Self {
        self.preferred_size = preferred_size;
        self
    }

    /// Sets `preferred_durations`.
    pub fn with_preferred_durations(mut self, preferred_durations: Vec<Duration>) -> Self {
        self.preferred_durations = preferred_durations;
        self
    }

    /// Sets `max_block_len`.
    pub fn with_max_block_len(mut self, max_block_len: usize) -> Self {
        self.max_block_len = max_block_len;
        self
    }

    /// Validates sizing configuration fields.
    pub fn validate(&self) -> Result<(), FluxError> {
        if self.preferred_size == 0 {
            return Err(FluxError::InvalidFormat(
                "preferred_size must be a positive integer, got 0".to_string(),
            ));
        }
        if self.max_block_len == 0 || self.max_block_len > MAX_BLOCK_LEN {
            return Err(FluxError::InvalidFormat(format!(
                "max_block_len must be an integer from 1 to {MAX_BLOCK_LEN}, got {}",
                self.max_block_len
            )));
        }
        if self.preferred_durations.is_empty() {
            return Err(FluxError::InvalidFormat(
                "preferred_durations must be non-empty".to_string(),
            ));
        }
        Ok(())
    }

    /// Converts and validates `preferred_durations` into sorted, deduplicated positive tick counts.
    pub fn resolve_durations(&self, unit: TimeUnit) -> Result<Vec<i64>, FluxError> {
        self.validate()?;
        let mut ticks = Vec::with_capacity(self.preferred_durations.len());
        for &d in &self.preferred_durations {
            let t = unit.duration_to_ticks(d)?;
            if t <= 0 {
                return Err(FluxError::InvalidFormat(format!(
                    "preferred_durations must be positive, got {d:?}"
                )));
            }
            ticks.push(t);
        }
        ticks.sort_unstable();
        ticks.dedup();
        Ok(ticks)
    }
}

/// Block sizing strategy for [`encode_tagged`] and [`upsert`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum BlockSizing {
    /// Fixed maximum samples per block (`1..=65535`).
    Fixed(usize),
    /// Epoch-aligned automatic time-block sizing.
    Time(TimeBlockSizing),
}

impl Default for BlockSizing {
    fn default() -> Self {
        Self::Time(TimeBlockSizing::default())
    }
}

impl BlockSizing {
    /// Validates this sizing configuration.
    pub fn validate(&self) -> Result<(), FluxError> {
        match self {
            BlockSizing::Fixed(bl) => {
                if *bl == 0 || *bl > MAX_BLOCK_LEN {
                    return Err(FluxError::InvalidFormat(format!(
                        "block_len must be from 1 to {MAX_BLOCK_LEN}, got {bl}"
                    )));
                }
                Ok(())
            }
            BlockSizing::Time(ts) => ts.validate(),
        }
    }

    /// Resolves into the tick-based [`group::BlockSizing`] for a specific [`TimeUnit`].
    fn to_group_sizing(&self, unit: TimeUnit) -> Result<group::BlockSizing, FluxError> {
        match self {
            BlockSizing::Fixed(bl) => {
                self.validate()?;
                Ok(group::BlockSizing::Fixed(*bl))
            }
            BlockSizing::Time(ts) => {
                let durs = ts.resolve_durations(unit)?;
                Ok(group::BlockSizing::Time {
                    preferred_size: ts.preferred_size,
                    preferred_durations: durs,
                    max_block_len: ts.max_block_len,
                })
            }
        }
    }
}

/// Validates that `ticks` is non-decreasing and contains no `INT64_MIN` (NaT).
fn validate_ticks(ticks: &[i64]) -> Result<(), FluxError> {
    if ticks.is_empty() {
        return Ok(());
    }
    for i in 1..ticks.len() {
        if ticks[i] < ticks[i - 1] {
            return Err(FluxError::InvalidFormat(decrease_error_message(ticks, i)));
        }
    }
    if ticks[0] == INT64_MIN {
        return Err(FluxError::InvalidFormat("times contain NaT".to_string()));
    }
    Ok(())
}

/// Computes epoch-aligned block sizes using pre-resolved positive tick durations.
///
/// This is the single shared implementation used by [`time_block_sizes`], [`encode_tagged`],
/// [`upsert`], and `signewton_rs`.
pub fn time_block_sizes_ticks(
    ticks: &[i64],
    preferred_size: usize,
    preferred_durations: &[i64],
    max_block_len: usize,
) -> Result<Vec<i64>, FluxError> {
    if preferred_size == 0 {
        return Err(FluxError::InvalidFormat(
            "preferred_size must be a positive integer, got 0".to_string(),
        ));
    }
    if max_block_len == 0 || max_block_len > MAX_BLOCK_LEN {
        return Err(FluxError::InvalidFormat(format!(
            "max_block_len must be an integer from 1 to {MAX_BLOCK_LEN}, got {max_block_len}"
        )));
    }
    if preferred_durations.is_empty() || preferred_durations.iter().any(|&d| d <= 0) {
        return Err(FluxError::InvalidFormat(
            "preferred_durations must be non-empty positive integers".to_string(),
        ));
    }
    validate_ticks(ticks)?;
    if ticks.is_empty() {
        return Ok(Vec::new());
    }
    let mut durs = preferred_durations.to_vec();
    durs.sort_unstable();
    durs.dedup();
    let sizing = group::BlockSizing::Time {
        preferred_size,
        preferred_durations: durs,
        max_block_len,
    };
    Ok(group::compute_block_sizes(ticks, &sizing))
}

/// Computes epoch-aligned block sizes for a non-decreasing timestamp array using `sizing`.
///
/// Returns per-block sample counts summing to `ticks.len()`.
pub fn time_block_sizes(
    ticks: &[i64],
    unit: TimeUnit,
    sizing: &TimeBlockSizing,
) -> Result<Vec<usize>, FluxError> {
    let durs = sizing.resolve_durations(unit)?;
    let sizes = time_block_sizes_ticks(ticks, sizing.preferred_size, &durs, sizing.max_block_len)?;
    Ok(sizes.into_iter().map(|s| s as usize).collect())
}

/// Finds contiguous time regions covered by `ticks` as sorted, disjoint half-open `[start, end)`
/// tick ranges, suitable for passing as `delete_ranges` to [`upsert`].
///
/// Adjacent samples separated by more than `max_gap` start a new region. Each region's outer
/// boundaries are padded by `deadband` on both sides, and overlapping or adjacent padded regions
/// are merged.
///
/// When `max_gap` or `deadband` is `None`, both are inferred from the median positive
/// inter-sample interval `dt`: `max_gap = floor(2.5 * dt)` (at least `1` when `dt > 0`) and
/// `deadband = floor(0.5 * dt)`.
pub fn contiguous_ranges(
    ticks: &[i64],
    max_gap: Option<i64>,
    deadband: Option<i64>,
) -> Result<Vec<(i64, i64)>, FluxError> {
    validate_ticks(ticks)?;
    if let Some(gap) = max_gap {
        if gap <= 0 {
            return Err(FluxError::InvalidFormat(format!(
                "max_gap must be positive, got {gap}"
            )));
        }
    }
    if let Some(pad) = deadband {
        if pad < 0 {
            return Err(FluxError::InvalidFormat(format!(
                "deadband must be non-negative, got {pad}"
            )));
        }
    }
    let n = ticks.len();
    if n == 0 {
        return Ok(Vec::new());
    }
    if ticks[n - 1] == i64::MAX {
        return Err(FluxError::InvalidFormat(
            "contiguous_ranges cannot form a half-open int64 range containing INT64_MAX"
                .to_string(),
        ));
    }

    // Unsigned differences avoid signed int64 overflow across spans > i64::MAX.
    let mut diffs = Vec::with_capacity(n.saturating_sub(1));
    let mut pos = Vec::new();
    for i in 1..n {
        let d = (ticks[i] as u64).wrapping_sub(ticks[i - 1] as u64);
        diffs.push(d);
        if d > 0 {
            pos.push(d);
        }
    }

    let cadence: u64 = if pos.is_empty() {
        0
    } else {
        pos.sort_unstable();
        let mid = pos.len() / 2;
        if pos.len() % 2 == 1 {
            pos[mid]
        } else {
            ((u128::from(pos[mid - 1]) + u128::from(pos[mid])) / 2) as u64
        }
    };

    let gap_ticks: u64 = match max_gap {
        Some(g) => g as u64,
        None => {
            if cadence > 0 {
                ((5u128 * u128::from(cadence)) / 2).clamp(1, u128::from(u64::MAX)) as u64
            } else {
                0
            }
        }
    };

    let pad_ticks: i128 = match deadband {
        Some(p) => i128::from(p),
        None => i128::from(cadence / 2),
    };

    let mut seg_starts = vec![0usize];
    if n > 1 && gap_ticks > 0 {
        for (i, &d) in diffs.iter().enumerate() {
            if d > gap_ticks {
                seg_starts.push(i + 1);
            }
        }
    }

    let min_valid = i128::from(INT64_MIN) + 1;
    let max_valid = i128::from(i64::MAX);
    let mut merged: Vec<(i64, i64)> = Vec::with_capacity(seg_starts.len());
    for (idx, &s_idx) in seg_starts.iter().enumerate() {
        let e_idx = if idx + 1 < seg_starts.len() {
            seg_starts[idx + 1]
        } else {
            n
        };
        let r0 = (i128::from(ticks[s_idx]) - pad_ticks).max(min_valid) as i64;
        let r1 = (i128::from(ticks[e_idx - 1]) + pad_ticks + 1).min(max_valid) as i64;
        if let Some(last) = merged.last_mut() {
            if r0 <= last.1 {
                last.1 = last.1.max(r1);
                continue;
            }
        }
        merged.push((r0, r1));
    }

    Ok(merged)
}

// ======================================================================================
// DecodedGroup zero-copy series views
// ======================================================================================

/// Zero-copy borrowed view of one series inside a decoded tagged [`DecodedGroup`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SeriesView<'a> {
    /// Series tag.
    pub tag: &'a str,
    /// Borrowed float64 samples for this series.
    pub values: &'a [f64],
    /// Borrowed `i64` timestamp ticks for this series (`None` if untimed).
    pub times: Option<&'a [i64]>,
    /// Borrowed per-block sample counts for this series.
    pub block_sizes: &'a [i64],
}

impl DecodedGroup {
    /// Returns the decoded group's [`TimeUnit`], or `None` if untimed.
    pub fn time_unit(&self) -> Option<TimeUnit> {
        TimeUnit::from_optional_code(self.time_unit).ok().flatten()
    }

    /// Returns `true` if this is a tagged block group.
    pub fn is_tagged(&self) -> bool {
        self.series.is_some()
    }

    /// Returns the stored series tags in group order, or `None` if untagged.
    pub fn tags(&self) -> Option<&[String]> {
        self.series.as_ref().map(|s| s.tags.as_slice())
    }

    /// Returns zero-copy [`SeriesView`] slices for every series in a tagged group, in stored
    /// order. Returns an error if the group is untagged.
    pub fn series(&self) -> Result<Vec<SeriesView<'_>>, FluxError> {
        let Some(table) = self.series.as_ref() else {
            return Err(FluxError::InvalidFormat(
                "the block group is untagged".to_string(),
            ));
        };
        let mut views = Vec::with_capacity(table.tags.len());
        let mut b_off = 0usize;
        let mut s_off = 0usize;
        for (tag, &block_count) in table.tags.iter().zip(table.block_counts.iter()) {
            let b_end = b_off + block_count;
            let block_slice = &self.block_sizes[b_off..b_end];
            let sample_count: usize = block_slice.iter().map(|&sz| sz as usize).sum();
            let s_end = s_off + sample_count;
            views.push(SeriesView {
                tag: tag.as_str(),
                values: &self.values[s_off..s_end],
                times: self.times.as_deref().map(|t| &t[s_off..s_end]),
                block_sizes: block_slice,
            });
            b_off = b_end;
            s_off = s_end;
        }
        Ok(views)
    }

    /// Returns a zero-copy [`SeriesView`] for `tag`, or `None` if the group is untagged or does
    /// not contain `tag`.
    pub fn series_by_tag(&self, tag: &str) -> Option<SeriesView<'_>> {
        let table = self.series.as_ref()?;
        let mut b_off = 0usize;
        let mut s_off = 0usize;
        for (stored_tag, &block_count) in table.tags.iter().zip(table.block_counts.iter()) {
            let b_end = b_off + block_count;
            let block_slice = &self.block_sizes[b_off..b_end];
            let sample_count: usize = block_slice.iter().map(|&sz| sz as usize).sum();
            let s_end = s_off + sample_count;
            if stored_tag == tag {
                return Some(SeriesView {
                    tag: stored_tag.as_str(),
                    values: &self.values[s_off..s_end],
                    times: self.times.as_deref().map(|t| &t[s_off..s_end]),
                    block_sizes: block_slice,
                });
            }
            b_off = b_end;
            s_off = s_end;
        }
        None
    }
}

// ======================================================================================
// SeriesInput & Options structs
// ======================================================================================

/// Input data and per-series options for one series in [`encode_tagged`].
#[derive(Debug, Clone, Copy)]
pub struct SeriesInput<'a> {
    /// Float64 samples for this series.
    pub values: &'a [f64],
    /// Non-decreasing integer timestamp ticks, one per sample.
    pub times: &'a [i64],
    /// Optional explicit per-block sample counts summing to `values.len()`.
    /// When `None`, [`TaggedOptions::block_sizing`] divides the series into blocks.
    pub block_sizes: Option<&'a [usize]>,
    /// Acceptable absolute error in this series' physical units (`0.0` means none).
    pub absolute_tolerance: f64,
}

impl<'a> SeriesInput<'a> {
    /// Creates a new [`SeriesInput`] with default `block_sizes: None` and
    /// `absolute_tolerance: 0.0`.
    pub const fn new(values: &'a [f64], times: &'a [i64]) -> Self {
        Self {
            values,
            times,
            block_sizes: None,
            absolute_tolerance: 0.0,
        }
    }

    /// Sets explicit per-block sample counts for this series.
    pub const fn with_block_sizes(mut self, block_sizes: &'a [usize]) -> Self {
        self.block_sizes = Some(block_sizes);
        self
    }

    /// Sets the per-series `absolute_tolerance`.
    pub const fn with_tolerance(mut self, absolute_tolerance: f64) -> Self {
        self.absolute_tolerance = absolute_tolerance;
        self
    }
}

/// Options for [`encode_group`] and [`encode_blocks`].
#[derive(Debug, Clone, Default)]
pub struct EncodeOptions<'a> {
    /// Scale-free encoder parameters.
    pub params: Params,
    /// Optional `(ticks, time_unit)` timestamp axis.
    pub times: Option<(&'a [i64], TimeUnit)>,
    /// Optional series tag (1..=255 UTF-8 bytes, no NUL) to produce a 1-series tagged group.
    pub tag: Option<&'a str>,
    /// Acceptable absolute error in the series' physical units (`0.0` means none).
    pub absolute_tolerance: f64,
    /// Compression effort (`1..=9`, default `4`).
    pub effort: Effort,
}

impl<'a> EncodeOptions<'a> {
    /// Sets `params`.
    pub const fn with_params(mut self, params: Params) -> Self {
        self.params = params;
        self
    }

    /// Attaches a timestamp axis `(ticks, unit)`.
    pub const fn with_times(mut self, ticks: &'a [i64], unit: TimeUnit) -> Self {
        self.times = Some((ticks, unit));
        self
    }

    /// Attaches a single-series tag.
    pub const fn with_tag(mut self, tag: &'a str) -> Self {
        self.tag = Some(tag);
        self
    }

    /// Sets `absolute_tolerance`.
    pub const fn with_tolerance(mut self, absolute_tolerance: f64) -> Self {
        self.absolute_tolerance = absolute_tolerance;
        self
    }

    /// Sets `effort`.
    pub const fn with_effort(mut self, effort: Effort) -> Self {
        self.effort = effort;
        self
    }
}

/// Options for [`encode_tagged`].
#[derive(Debug, Clone)]
pub struct TaggedOptions {
    /// Scale-free encoder parameters shared across the group.
    pub params: Params,
    /// Fallback block sizing for series without explicit `block_sizes`.
    pub block_sizing: BlockSizing,
    /// Compression effort (`1..=9`, default `4`).
    pub effort: Effort,
    /// Storage order of series in the group (default [`SeriesOrder::Shape`]).
    pub order: SeriesOrder,
}

impl Default for TaggedOptions {
    fn default() -> Self {
        Self {
            params: Params::default(),
            block_sizing: BlockSizing::default(),
            effort: Effort::default(),
            order: SeriesOrder::Shape,
        }
    }
}

impl TaggedOptions {
    /// Sets `params`.
    pub fn with_params(mut self, params: Params) -> Self {
        self.params = params;
        self
    }

    /// Sets `block_sizing`.
    pub fn with_block_sizing(mut self, block_sizing: BlockSizing) -> Self {
        self.block_sizing = block_sizing;
        self
    }

    /// Sets `effort`.
    pub fn with_effort(mut self, effort: Effort) -> Self {
        self.effort = effort;
        self
    }

    /// Sets `order`.
    pub fn with_order(mut self, order: SeriesOrder) -> Self {
        self.order = order;
        self
    }
}

/// Options for [`update`].
#[derive(Debug, Clone, Default)]
pub struct UpdateOptions {
    /// Scale-free encoder parameters.
    pub params: Params,
    /// Acceptable absolute error in the series' physical units (`0.0` means none).
    pub absolute_tolerance: f64,
    /// Compression effort (`1..=9`, default `4`).
    pub effort: Effort,
}

impl UpdateOptions {
    /// Sets `params`.
    pub const fn with_params(mut self, params: Params) -> Self {
        self.params = params;
        self
    }

    /// Sets `absolute_tolerance`.
    pub const fn with_tolerance(mut self, absolute_tolerance: f64) -> Self {
        self.absolute_tolerance = absolute_tolerance;
        self
    }

    /// Sets `effort`.
    pub const fn with_effort(mut self, effort: Effort) -> Self {
        self.effort = effort;
        self
    }
}

/// Options for [`upsert`].
#[derive(Debug, Clone, Default)]
pub struct UpsertOptions<'a> {
    /// Scale-free encoder parameters (`time_error` must be `0.0` when new samples are provided).
    pub params: Params,
    /// Optional half-open `[start, end)` tick ranges deleted before inserting new samples.
    pub delete_ranges: &'a [(i64, i64)],
    /// Optional inclusive lower bound on incoming `ticks`.
    pub start_time: Option<i64>,
    /// Optional exclusive upper bound on incoming `ticks`.
    pub end_time: Option<i64>,
    /// Block sizing for freshly encoded / merged regions.
    pub block_sizing: BlockSizing,
    /// Acceptable absolute error in the series' physical units (`0.0` means none).
    pub absolute_tolerance: f64,
    /// Compression effort (`1..=9`, default `4`).
    pub effort: Effort,
}

impl<'a> UpsertOptions<'a> {
    /// Sets `params`.
    pub fn with_params(mut self, params: Params) -> Self {
        self.params = params;
        self
    }

    /// Sets `delete_ranges`.
    pub fn with_delete_ranges(mut self, delete_ranges: &'a [(i64, i64)]) -> Self {
        self.delete_ranges = delete_ranges;
        self
    }

    /// Sets `start_time`.
    pub fn with_start_time(mut self, start_time: i64) -> Self {
        self.start_time = Some(start_time);
        self
    }

    /// Sets `end_time`.
    pub fn with_end_time(mut self, end_time: i64) -> Self {
        self.end_time = Some(end_time);
        self
    }

    /// Sets `block_sizing`.
    pub fn with_block_sizing(mut self, block_sizing: BlockSizing) -> Self {
        self.block_sizing = block_sizing;
        self
    }

    /// Sets `absolute_tolerance`.
    pub fn with_tolerance(mut self, absolute_tolerance: f64) -> Self {
        self.absolute_tolerance = absolute_tolerance;
        self
    }

    /// Sets `effort`.
    pub fn with_effort(mut self, effort: Effort) -> Self {
        self.effort = effort;
        self
    }
}

/// Options for [`split_tagged`].
#[derive(Debug, Clone)]
pub struct SplitOptions {
    /// Compression effort for each output zstd frame (`1..=9`, default `4`).
    pub effort: Effort,
    /// If `true` (default), each output is a 1-series tagged group preserving its tag;
    /// if `false`, outputs are untagged groups.
    pub keep_tag: bool,
}

impl Default for SplitOptions {
    fn default() -> Self {
        Self {
            effort: Effort::default(),
            keep_tag: true,
        }
    }
}

impl SplitOptions {
    /// Sets `effort`.
    pub const fn with_effort(mut self, effort: Effort) -> Self {
        self.effort = effort;
        self
    }

    /// Sets `keep_tag`.
    pub const fn with_keep_tag(mut self, keep_tag: bool) -> Self {
        self.keep_tag = keep_tag;
        self
    }
}

// ======================================================================================
// Top-level operations
// ======================================================================================

fn fixed_block_sizes(num_samples: usize, block_len: usize) -> Result<Vec<i64>, FluxError> {
    if block_len == 0 || block_len > MAX_BLOCK_LEN {
        return Err(FluxError::InvalidFormat(format!(
            "block_len must be from 1 to {MAX_BLOCK_LEN}, got {block_len}"
        )));
    }
    if num_samples == 0 {
        return Ok(Vec::new());
    }
    let num_blocks = num_samples.div_ceil(block_len);
    let mut sizes = vec![block_len as i64; num_blocks];
    sizes[num_blocks - 1] = (num_samples - (num_blocks - 1) * block_len) as i64;
    Ok(sizes)
}

/// Encodes a non-empty series into fixed-size blocks of `block_len` samples (the last block may
/// be short).
pub fn encode_group(
    samples: &[f64],
    block_len: usize,
    opts: &EncodeOptions<'_>,
) -> Result<EncodedGroup, FluxError> {
    if samples.is_empty() {
        return Err(FluxError::InvalidFormat(
            "samples must be non-empty".to_string(),
        ));
    }
    let sizes = fixed_block_sizes(samples.len(), block_len)?;
    let params = opts.params.to_encode_params(opts.absolute_tolerance)?;
    let policy = opts.effort.policy();
    let (ticks, time_unit) = match opts.times {
        Some((t, u)) => (Some(t), u.to_code()),
        None => (None, 0),
    };
    group::encode_group(
        samples,
        &sizes,
        ticks,
        time_unit,
        opts.params.time_error,
        true,
        &params,
        policy.layout,
        policy.flush,
        policy.zstd_levels,
        opts.tag,
    )
}

/// Encodes a series partitioned into explicit per-block sample counts summing to `samples.len()`.
pub fn encode_blocks(
    samples: &[f64],
    block_sizes: &[usize],
    opts: &EncodeOptions<'_>,
) -> Result<EncodedGroup, FluxError> {
    let mut sizes = Vec::with_capacity(block_sizes.len());
    let mut total = 0usize;
    for &sz in block_sizes {
        if sz > MAX_BLOCK_LEN {
            return Err(FluxError::InvalidFormat(format!(
                "block sizes must be from 0 to {MAX_BLOCK_LEN}, got {sz}"
            )));
        }
        total = total
            .checked_add(sz)
            .ok_or_else(|| FluxError::InvalidFormat("block_sizes sum overflows".to_string()))?;
        sizes.push(sz as i64);
    }
    if total != samples.len() {
        return Err(FluxError::InvalidFormat(format!(
            "block_sizes add up to {total}, not the {} samples of input",
            samples.len()
        )));
    }
    let params = opts.params.to_encode_params(opts.absolute_tolerance)?;
    let policy = opts.effort.policy();
    let (ticks, time_unit) = match opts.times {
        Some((t, u)) => (Some(t), u.to_code()),
        None => (None, 0),
    };
    group::encode_group(
        samples,
        &sizes,
        ticks,
        time_unit,
        opts.params.time_error,
        true,
        &params,
        policy.layout,
        policy.flush,
        policy.zstd_levels,
        opts.tag,
    )
}

/// Encodes several tagged timed series into a single compressed block group.
pub fn encode_tagged(
    series: &[(&str, SeriesInput<'_>)],
    unit: TimeUnit,
    opts: &TaggedOptions,
) -> Result<EncodedGroup, FluxError> {
    opts.params.validate()?;
    let group_sizing = opts.block_sizing.to_group_sizing(unit)?;
    let base_params = EncodeParams {
        min_bits: opts.params.min_quantize_bits,
        max_bits: opts.params.max_quantize_bits,
        orders_mask: opts.params.diff_orders.mask(),
        noise_factor: opts.params.noise_floor_sigma,
        target_bits: opts.params.target_bits_per_sample.unwrap_or(0.0),
        grids: opts.params.grids.to_code(),
        tolerance_exp: NO_FLOOR_EXP,
        tol_step: 0.0,
    };

    let mut owned_sizes: Vec<Vec<i64>> = Vec::with_capacity(series.len());
    let mut tolerances: Vec<(i16, f64)> = Vec::with_capacity(series.len());
    for &(tag, item) in series {
        let tol = check_absolute_tolerance(item.absolute_tolerance)?;
        tolerances.push((tolerance_exponent(tol), tolerance_step(tol)));
        if item.times.len() != item.values.len() {
            return Err(FluxError::InvalidFormat(format!(
                "series {tag:?}: {} times for {} samples",
                item.times.len(),
                item.values.len()
            )));
        }
        let sizes = match item.block_sizes {
            Some(explicit) => {
                let mut out = Vec::with_capacity(explicit.len());
                let mut sum = 0usize;
                for &sz in explicit {
                    if sz > MAX_BLOCK_LEN {
                        return Err(FluxError::InvalidFormat(format!(
                            "series {tag:?}: block sizes must be from 0 to {MAX_BLOCK_LEN}, got {sz}"
                        )));
                    }
                    sum = sum.checked_add(sz).ok_or_else(|| {
                        FluxError::InvalidFormat(format!(
                            "series {tag:?}: block_sizes sum overflows"
                        ))
                    })?;
                    out.push(sz as i64);
                }
                if sum != item.values.len() {
                    return Err(FluxError::InvalidFormat(format!(
                        "series {tag:?}: block_sizes don't add up to its samples"
                    )));
                }
                out
            }
            None => {
                validate_ticks(item.times)?;
                group::compute_block_sizes(item.times, &group_sizing)
            }
        };
        owned_sizes.push(sizes);
    }

    let tagged: Vec<TaggedSeries<'_>> = series
        .iter()
        .zip(owned_sizes.iter())
        .zip(tolerances.iter())
        .map(|((&(tag, item), sizes), &tol)| TaggedSeries {
            tag,
            samples: item.values,
            block_sizes: sizes,
            ticks: Some(item.times),
            tolerance: Some(tol),
        })
        .collect();

    let policy = opts.effort.policy();
    let encoded = group::encode_tagged_group(
        &tagged,
        unit.to_code(),
        opts.params.time_error,
        &base_params,
        policy.layout,
        policy.flush,
        policy.zstd_levels,
        opts.order,
    )?;
    Ok(encoded.group)
}

/// Decompresses, validates, and decodes a complete compressed block group.
pub fn decode_group(payload: &[u8]) -> Result<DecodedGroup, FluxError> {
    decoder::decode_group(payload)
}

/// Replacement block tuple `(block_index, samples, optional_ticks)` passed to [`update`].
pub type BlockReplacement<'a> = (usize, &'a [f64], Option<&'a [i64]>);

/// Replaces or appends whole blocks in an existing single-series (or untagged) block group via
/// binary splicing, carrying untouched blocks over verbatim.
///
/// Each tuple in `replacements` is `(block_index, samples, optional_ticks)`. Indices may be in
/// any order (they are sorted internally) and must be unique.
pub fn update(
    payload: &[u8],
    replacements: &[BlockReplacement<'_>],
    opts: &UpdateOptions,
) -> Result<UpdatedGroup, FluxError> {
    let params = opts.params.to_encode_params(opts.absolute_tolerance)?;
    let policy = opts.effort.policy();
    let header = parse_header(payload).map_err(FluxError::InvalidFormat)?;
    let has_time = header.time_unit != 0;

    if replacements.is_empty() {
        let empty_ticks = has_time.then_some(&[][..]);
        return group::update_group(
            payload,
            &[],
            &[],
            &[],
            empty_ticks,
            opts.params.time_error,
            &params,
            policy.layout,
            policy.flush,
            policy.zstd_levels,
        );
    }

    let mut order: Vec<usize> = (0..replacements.len()).collect();
    order.sort_by_key(|&i| replacements[i].0);

    let mut indices = Vec::with_capacity(replacements.len());
    let mut block_sizes = Vec::with_capacity(replacements.len());
    let mut samples = Vec::new();
    let mut ticks_buf = has_time.then(Vec::new);

    for (pos, &i) in order.iter().enumerate() {
        let (idx, block_samples, block_ticks) = replacements[i];
        if idx >= MAX_BLOCKS {
            return Err(FluxError::InvalidFormat(format!(
                "a block group holds at most {MAX_BLOCKS} blocks, got block index {idx}"
            )));
        }
        if pos > 0 && idx == replacements[order[pos - 1]].0 {
            return Err(FluxError::InvalidFormat(format!(
                "duplicate block index {idx} in update"
            )));
        }
        if block_samples.len() > MAX_BLOCK_LEN {
            return Err(FluxError::InvalidFormat(format!(
                "block sizes must be from 0 to {MAX_BLOCK_LEN}, got {}",
                block_samples.len()
            )));
        }
        if has_time {
            let Some(bt) = block_ticks else {
                return Err(FluxError::InvalidFormat(
                    "the block group has a time axis: times are required".to_string(),
                ));
            };
            if bt.len() != block_samples.len() {
                return Err(FluxError::InvalidFormat(format!(
                    "block {idx}: times length {} does not match samples length {}",
                    bt.len(),
                    block_samples.len()
                )));
            }
            ticks_buf.as_mut().unwrap().extend_from_slice(bt);
        } else if block_ticks.is_some() {
            return Err(FluxError::InvalidFormat(
                "the block group has no time axis: times must be None".to_string(),
            ));
        }
        indices.push(idx as i64);
        block_sizes.push(block_samples.len() as i64);
        samples.extend_from_slice(block_samples);
    }

    group::update_group(
        payload,
        &indices,
        &samples,
        &block_sizes,
        ticks_buf.as_deref(),
        opts.params.time_error,
        &params,
        policy.layout,
        policy.flush,
        policy.zstd_levels,
    )
}

/// Validates, sorts, drops empty, and coalesces overlapping/adjacent `[start, end)` delete ranges.
pub fn normalize_delete_ranges(ranges: &[(i64, i64)]) -> Result<Vec<(i64, i64)>, FluxError> {
    let mut non_empty = Vec::with_capacity(ranges.len());
    for (idx, &(start, end)) in ranges.iter().enumerate() {
        if start == INT64_MIN || end == INT64_MIN {
            return Err(FluxError::InvalidFormat(
                "delete_ranges contain NaT".to_string(),
            ));
        }
        if end < start {
            return Err(FluxError::InvalidFormat(format!(
                "delete range {idx} ends before it starts"
            )));
        }
        if end > start {
            non_empty.push((start, end));
        }
    }
    non_empty.sort_unstable();
    let mut merged: Vec<(i64, i64)> = Vec::with_capacity(non_empty.len());
    for (start, end) in non_empty {
        if let Some(last) = merged.last_mut() {
            if start <= last.1 {
                last.1 = last.1.max(end);
                continue;
            }
        }
        merged.push((start, end));
    }
    Ok(merged)
}

/// Single-pass timestamp-keyed upsert and range deletion for a timed single-series (or untagged)
/// block group, carrying untouched blocks over verbatim without re-quantizing.
pub fn upsert(
    payload: &[u8],
    samples: &[f64],
    ticks: &[i64],
    opts: &UpsertOptions<'_>,
) -> Result<UpdatedGroup, FluxError> {
    let header = parse_header(payload).map_err(FluxError::InvalidFormat)?;
    let unit = TimeUnit::from_optional_code(header.time_unit)?.ok_or_else(|| {
        FluxError::InvalidFormat("the block group has no time axis: use update".to_string())
    })?;
    if header.num_series > 1 {
        return Err(FluxError::InvalidFormat(
            "cannot upsert into a group of several series; call split_tagged first".to_string(),
        ));
    }
    let params = opts.params.to_encode_params(opts.absolute_tolerance)?;
    if !samples.is_empty() && opts.params.time_error > 0.0 {
        return Err(FluxError::InvalidFormat(
            "upsert stores new times exactly: params.time_error must be 0".to_string(),
        ));
    }
    let group_sizing = opts.block_sizing.to_group_sizing(unit)?;
    let delete_ranges = normalize_delete_ranges(opts.delete_ranges)?;
    let policy = opts.effort.policy();

    group::upsert_group(
        payload,
        samples,
        ticks,
        &delete_ranges,
        opts.start_time,
        opts.end_time,
        &group_sizing,
        &params,
        policy.layout,
        policy.flush,
        policy.zstd_levels,
    )
}

/// Losslessly demultiplexes a tagged block group into per-tag standalone block groups without
/// decoding or re-quantizing samples.
pub fn split_tagged(
    payload: &[u8],
    tags: Option<&[&str]>,
    opts: &SplitOptions,
) -> Result<Vec<(String, Vec<u8>)>, FluxError> {
    let policy = opts.effort.policy();
    group::split_tagged_group(
        payload,
        tags,
        policy.layout,
        policy.flush,
        policy.zstd_levels,
        opts.keep_tag,
    )
}

/// Losslessly concatenates one or more non-overlapping single-series (or untagged) block groups
/// without re-quantizing.
pub fn concat(payloads: &[&[u8]], effort: Effort) -> Result<Vec<u8>, FluxError> {
    let policy = effort.policy();
    group::concat_groups(payloads, policy.layout, policy.flush, policy.zstd_levels)
}

/// Losslessly slices blocks `[start_block, end_block)` from a single-series (or untagged) block
/// group without decoding or re-quantizing.
pub fn slice_blocks(
    payload: &[u8],
    start_block: usize,
    end_block: usize,
    effort: Effort,
) -> Result<Vec<u8>, FluxError> {
    let policy = effort.policy();
    group::slice_group_blocks(
        payload,
        start_block,
        end_block,
        policy.layout,
        policy.flush,
        policy.zstd_levels,
    )
}
