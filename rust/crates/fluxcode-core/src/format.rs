// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Garry Boyer
//! Uncompressed block-group wire format: constants, header encoding/parsing, section offsets,
//! byte-planed column readers/writers, and body layout validation.
//!
//! A block group consists of an 8-byte little-endian header (or 10-byte header when
//! `GROUP_FLAG_SERIES` is set, adding a uint16 `num_series`) followed by a zstd-compressed body.
//! The uncompressed body is laid out in contiguous sections:
//! 0. Optional `SeriesTable` prefix (`series_block_counts` + `series_layouts` bitmask +
//!    NUL-terminated UTF-8 tags) when `GROUP_FLAG_SERIES` is set.
//! 1. Per-block metadata columns (flags, block sizes, grid exponents, grid scales, block anchors),
//!    each multi-byte column stored byte-planed (all byte 0s, then all byte 1s, ...).
//! 2. Optional per-block time columns (3 × 8 bytes per block: `time_starts`, `time_steps`,
//!    `time_ref_quotients`) when a time axis is present.
//! 3. Residual planes: zigzag-encoded 16-bit signed residuals, padded per block to whole 8-sample
//!    groups (`SAMPLES_PER_PLANE_BYTE`), stored either as 2 byte planes or 16 bit planes.
//! 4. 2-bit sample-code planes for blocks with `BLOCK_FLAG_SAMPLE_CODES` set (non-finite or
//!    escaped samples), stored as 2 bit planes of 1 byte per 8-sample group.
//! 5. Optional time residual bit planes (32 low planes for irregular blocks, then 32 high planes
//!    for wide-time blocks) when a time axis is present.
//! 6. Escaped IEEE 754 float64 values, stored byte-planed (all byte 0s, ..., all byte 7s).
//! 7. Optional 8-byte little-endian uint64 `group_time_step` trailer when header flag bit 4 is set.

// ======================================================================================
// Per-block flag bits (stored in the `block_flags` column)
// ======================================================================================

/// Block flag mask: predictor difference order (bits 0–1, values `0..=3`).
pub const BLOCK_FLAG_ORDER: u8 = 0x03;
/// Block flag bit 2: decimal quantization (base 10 instead of base 2).
pub const BLOCK_FLAG_DECIMAL: u8 = 0x04;
/// Block flag bit 3: 2-bit sample-code planes present (non-finite or escaped values).
pub const BLOCK_FLAG_SAMPLE_CODES: u8 = 0x08;
/// Block flag bit 4: irregular timestamps with time residual planes (time axis only).
pub const BLOCK_FLAG_IRREGULAR_TIME: u8 = 0x10;
/// Block flag bit 5: wide time residuals in 64 bit planes instead of 32 (requires bit 4).
pub const BLOCK_FLAG_WIDE_TIME: u8 = 0x20;
/// Block flag bit 6: scaled grid with step `(N / D) * 2^e` (or `10^p` with bit 2).
pub const BLOCK_FLAG_SCALED: u8 = 0x40;
/// Block flag bit 7: reserved; decoders reject any block with this bit set.
pub const BLOCK_FLAG_RESERVED: u8 = 0x80;

// ======================================================================================
// Group header flag bits (stored in byte 1 of the group header)
// ======================================================================================

/// Group header flag bit 0: on untagged groups, residual section uses 2 byte planes instead of
/// 16 bit planes. Must be 0 on tagged groups (which carry per-series layouts in the series table).
pub const GROUP_FLAG_BYTE_PLANES: u8 = 0x01;
/// Bit shift of the 3-bit time-unit field inside the group header flags byte (bits 1–3).
pub const GROUP_FLAG_TIME_UNIT_SHIFT: u8 = 1;
/// Bit mask for the 3-bit time-unit field inside the group header flags byte (bits 1–3).
pub const GROUP_FLAG_TIME_UNIT_MASK: u8 = 0x0E;
/// Group header flag bit 4: a uint64 `group_time_step` trailer is present (time axis only).
pub const GROUP_FLAG_GROUP_TIME_STEP: u8 = 0x10;
/// Group header flag bit 5: the group is tagged. The header carries a uint16 `num_series`
/// (`>= 1`) in bytes 8–9, and the body starts with the series table.
pub const GROUP_FLAG_SERIES: u8 = 0x20;
/// Group header flag bits 6–7: reserved; decoders reject any group with these bits set.
pub const GROUP_FLAG_RESERVED: u8 = 0xC0;
/// Extra header bytes of a tagged group (`num_series`, uint16).
pub const SERIES_HEADER_BYTES: usize = 2;
/// Maximum UTF-8 byte length of one series tag.
pub const MAX_TAG_BYTES: usize = 255;
/// Maximum number of series in one block group.
pub const MAX_SERIES: usize = 0xFFFF;
/// Maximum time-unit code representable in the header's 3-bit field.
const MAX_TIME_UNIT: u8 = 7;

/// Byte length of the optional uint64 `group_time_step` trailer.
pub const GROUP_TIME_STEP_BYTES: usize = 8;

/// Wire-format version written to byte 0 of every block-group header.
pub const FORMAT_VERSION: u8 = 1;
/// Byte length of an untagged block group's uncompressed header (a tagged group's header adds
/// `SERIES_HEADER_BYTES`).
pub const HEADER_BYTES: usize = 8;

// ======================================================================================
// Group & block size limits
// ======================================================================================

/// Maximum samples per block (`block_sizes` is `u16`).
pub const MAX_BLOCK_LEN: usize = 0xFFFF;
/// Maximum blocks per group (header `num_blocks` is `u16`).
pub const MAX_BLOCKS: usize = 0xFFFF;
/// Maximum sample count accepted by decoders before decompressing a zstd frame.
pub const MAX_GROUP_SAMPLES: usize = 1 << 26;
/// Blocks with at most this many samples skip statistical analysis and use order 0.
pub const SHORT_BLOCK_LEN: usize = 8;

// ======================================================================================
// Two-bit sample exception codes
// ======================================================================================

/// Two-bit sample code (`00b`): sample is quantized on the block's grid.
pub const CODE_ON_GRID: u8 = 0;
/// Two-bit sample code (`01b`): canonical quiet NaN.
pub const CODE_NAN: u8 = 1;
/// Two-bit sample code (`10b`): escaped float64 value (`±inf` or outlier) from the trailer.
pub const CODE_ESCAPE: u8 = 2;
/// Two-bit sample code (`11b`): repeat of the block's previous escaped float64 value.
pub const CODE_REPEAT_ESCAPE: u8 = 3;

// ======================================================================================
// Time unit codes
// ======================================================================================

/// Time unit codes stored in group header flags bits 1–3 (`0` means no time axis).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum TimeUnitCode {
    /// No time axis present.
    None = 0,
    /// Timestamps in seconds (`datetime64[s]`).
    Seconds = 1,
    /// Timestamps in milliseconds (`datetime64[ms]`).
    Milliseconds = 2,
    /// Timestamps in microseconds (`datetime64[us]`).
    Microseconds = 3,
    /// Timestamps in nanoseconds (`datetime64[ns]`).
    Nanoseconds = 4,
}

/// Largest supported `TimeUnitCode` value (`Nanoseconds = 4`).
pub const MAX_VALID_TIME_UNIT: u8 = TimeUnitCode::Nanoseconds as u8;

// ======================================================================================
// Quantization exponent and scale bounds
// ======================================================================================

/// Minimum valid power-of-two exponent (step of the smallest IEEE-754 subnormal double).
pub const E_MIN: i16 = -1074;
/// Maximum valid power-of-two exponent.
pub const E_MAX: i16 = 1023;
/// Minimum valid decimal exponent (`10^-22` is an exact IEEE-754 double).
pub const P_MIN: i16 = -22;
/// Maximum valid decimal exponent (`10^22` is an exact IEEE-754 double).
pub const P_MAX: i16 = 22;
/// Minimum power-of-two exponent for a scaled grid so `(K0 + N * q) * 2^e` is a normal double.
pub const SCALED_E_MIN: i16 = -1022;
/// Maximum power-of-two exponent for a scaled grid so `(K0 + N * q) * 2^e < 2^53 * 2^970` stays
/// finite.
pub const SCALED_E_MAX: i16 = 970;
/// Maximum decimal exponent for a scaled grid (reconstruction divides by `D * 10^-p` in one
/// rounding).
pub const SCALED_P_MAX: i16 = 0;
/// Bit shift of denominator `D` inside packed `u32` `grid_scales` (`N | (D << 16)`).
pub const SCALE_SHIFT: u32 = 16;
/// 16-bit mask for numerator `N` and denominator `D` in `grid_scales` (`1..=65535`).
pub const SCALE_MASK: u32 = 0xFFFF;
/// Exclusive magnitude bound on decimal/scaled anchor index `K0` so `K0 + N * q` stays below `2^53`.
pub const INDEX_LIMIT: i64 = 1i64 << 52;
/// Upper bound on integers representable exactly in IEEE-754 float64.
pub const EXACT_INT_LIMIT: i64 = 1i64 << 53;

// ======================================================================================
// Column and plane byte widths
// ======================================================================================

/// Byte width of each block's flags entry (`u8`).
pub const BYTES_PER_FLAGS: usize = 1;
/// Byte width of each block's sample-count entry (`u16`).
pub const BYTES_PER_SIZE: usize = 2;
/// Byte width of each block's grid-exponent entry (`i16`).
pub const BYTES_PER_EXPONENT: usize = 2;
/// Byte width of each block's grid-scale entry (`u32`).
pub const BYTES_PER_SCALE: usize = 4;
/// Byte width of each block's anchor value (`i64` or `f64` bits).
pub const BYTES_PER_ANCHOR: usize = 8;
/// Total metadata bytes per block across flags, sizes, grid exponents, grid scales, and anchors.
pub const METADATA_BYTES_PER_BLOCK: usize =
    BYTES_PER_FLAGS + BYTES_PER_SIZE + BYTES_PER_EXPONENT + BYTES_PER_SCALE + BYTES_PER_ANCHOR;
/// Byte width of each per-block time metadata column (`time_starts`, `time_steps`,
/// `time_ref_quotients`).
pub const BYTES_PER_TIME_COLUMN: usize = 8;
/// Total time-column bytes per block (three 8-byte columns) when a time axis is present.
pub const TIME_BYTES_PER_BLOCK: usize = 3 * BYTES_PER_TIME_COLUMN;

/// Number of samples grouped into a single byte of each bit plane (8 samples → 1 plane byte).
pub const SAMPLES_PER_PLANE_BYTE: usize = 8;
/// Bytes per sample in the residual field (`i16` differences mod `2^16`).
pub const BYTES_PER_RESIDUAL_SAMPLE: usize = 2;
/// Number of bit planes representing 16-bit zigzag-encoded residuals.
pub const BIT_PLANES: usize = 16;
/// Residual bytes per 8-sample group (16 bit planes × 1 byte, or 2 byte planes × 8 bytes).
pub const RESIDUAL_BYTES_PER_PLANE_BYTE: usize = BIT_PLANES;
/// Bits per sample in the sample-code planes (2 bit planes).
pub const BITS_PER_SAMPLE_CODE: usize = 2;
/// Sample-code bytes per 8-sample group for a flagged block (2 bit planes × 1 byte).
pub const CODE_BYTES_PER_PLANE_BYTE: usize = 2;
/// Number of bit planes in the low half of time residuals (planes 0–31); wide blocks add 32 more.
pub const TIME_LOW_PLANES: usize = 32;
/// Byte width of each escaped IEEE 754 float64 value in the escaped-values trailer.
pub const BYTES_PER_ESCAPED_VALUE: usize = 8;

// ======================================================================================
// Grid scale validation and plane-byte alignment
// ======================================================================================

/// Checks whether a scaled grid's exponent, numerator `num`, and denominator `den` are valid.
///
/// Both `num` and `den` must lie in `1..=65535`. For decimal grids (`decimal == true`), the
/// exponent `p` must lie in `[P_MIN, SCALED_P_MAX]` and `D * 5^-p < 2^53` (so `D * 10^-p` is an
/// exact IEEE-754 float64). For binary grids, `e` must lie in `[SCALED_E_MIN, SCALED_E_MAX]`.
#[inline]
pub fn scale_valid(decimal: bool, exponent: i16, num: u32, den: u32) -> bool {
    if !(1..=SCALE_MASK).contains(&num) || !(1..=SCALE_MASK).contains(&den) {
        return false;
    }
    if decimal {
        // D * 10^-p = (D * 5^-p) * 2^-p is an exact float64 iff D * 5^-p < 2^53.
        // Since -exponent <= 22, 5^22 = 2_384_185_791_015_625 fits comfortably in i64.
        (P_MIN..=SCALED_P_MAX).contains(&exponent)
            && 5i64.pow((-exponent) as u32) < EXACT_INT_LIMIT / i64::from(den)
    } else {
        (SCALED_E_MIN..=SCALED_E_MAX).contains(&exponent)
    }
}

/// Computes the number of bytes per bit plane needed for a block of `block_len` samples
/// (`ceil(block_len / 8)`).
#[inline(always)]
pub fn plane_byte_count(block_len: usize) -> usize {
    block_len.div_ceil(SAMPLES_PER_PLANE_BYTE)
}

// ======================================================================================
// Column and plane field byte-offset helpers within an uncompressed body
// ======================================================================================

/// Returns the byte offset of the `block_sizes` column in an uncompressed body.
#[inline(always)]
pub fn block_sizes_start(num_blocks: usize) -> usize {
    BYTES_PER_FLAGS * num_blocks
}

/// Returns the byte offset of the `grid_exponents` column in an uncompressed body.
#[inline(always)]
pub fn grid_exponents_start(num_blocks: usize) -> usize {
    (BYTES_PER_FLAGS + BYTES_PER_SIZE) * num_blocks
}

/// Returns the byte offset of the `grid_scales` column in an uncompressed body.
#[inline(always)]
pub fn grid_scales_start(num_blocks: usize) -> usize {
    (BYTES_PER_FLAGS + BYTES_PER_SIZE + BYTES_PER_EXPONENT) * num_blocks
}

/// Returns the byte offset of the `block_anchors` column in an uncompressed body.
#[inline(always)]
pub fn block_anchors_start(num_blocks: usize) -> usize {
    (BYTES_PER_FLAGS + BYTES_PER_SIZE + BYTES_PER_EXPONENT + BYTES_PER_SCALE) * num_blocks
}

/// Returns the byte offset of the `time_starts` column in an uncompressed body (time axis only).
#[inline(always)]
pub fn time_starts_start(num_blocks: usize) -> usize {
    METADATA_BYTES_PER_BLOCK * num_blocks
}

/// Returns the byte offset of the `time_steps` column in an uncompressed body (time axis only).
#[inline(always)]
pub fn time_steps_start(num_blocks: usize) -> usize {
    (METADATA_BYTES_PER_BLOCK + BYTES_PER_TIME_COLUMN) * num_blocks
}

/// Returns the byte offset of the `time_ref_quotients` column in an uncompressed body (time axis
/// only).
#[inline(always)]
pub fn time_ref_quotients_start(num_blocks: usize) -> usize {
    (METADATA_BYTES_PER_BLOCK + 2 * BYTES_PER_TIME_COLUMN) * num_blocks
}

/// Returns the byte offset where the residual planes begin, immediately after per-block metadata
/// (and optional per-block time columns).
#[inline(always)]
pub fn residual_start(num_blocks: usize, has_time: bool) -> usize {
    (METADATA_BYTES_PER_BLOCK + if has_time { TIME_BYTES_PER_BLOCK } else { 0 }) * num_blocks
}

/// Returns the byte offset where `sample_code_planes` begin, immediately after `residual_planes`.
#[inline(always)]
pub fn sample_code_planes_start(
    num_blocks: usize,
    num_plane_bytes: usize,
    has_time: bool,
) -> usize {
    residual_start(num_blocks, has_time) + RESIDUAL_BYTES_PER_PLANE_BYTE * num_plane_bytes
}

/// Returns the byte offset where low time residual bit planes (0–31) begin (time axis only).
#[inline(always)]
pub fn time_low_planes_start(
    num_blocks: usize,
    num_plane_bytes: usize,
    num_code_plane_bytes: usize,
) -> usize {
    sample_code_planes_start(num_blocks, num_plane_bytes, true)
        + CODE_BYTES_PER_PLANE_BYTE * num_code_plane_bytes
}

/// Returns the byte offset where high time residual bit planes (32–63) begin (time axis only).
#[inline(always)]
pub fn time_high_planes_start(
    num_blocks: usize,
    num_plane_bytes: usize,
    num_code_plane_bytes: usize,
    num_time_low_bytes: usize,
) -> usize {
    time_low_planes_start(num_blocks, num_plane_bytes, num_code_plane_bytes)
        + TIME_LOW_PLANES * num_time_low_bytes
}

// ======================================================================================
// Byte-planed metadata column readers and writers
// ======================================================================================

/// Reads a block's `u16` value from a byte-planed metadata column.
#[inline(always)]
pub fn get_uint16(body: &[u8], field_start: usize, num_blocks: usize, block_idx: usize) -> u16 {
    u16::from(body[field_start + block_idx])
        | (u16::from(body[field_start + num_blocks + block_idx]) << 8)
}

/// Reads a block's `i16` value from a byte-planed metadata column.
#[inline(always)]
pub fn get_int16(body: &[u8], field_start: usize, num_blocks: usize, block_idx: usize) -> i16 {
    get_uint16(body, field_start, num_blocks, block_idx) as i16
}

/// Reads a block's `u32` value from a byte-planed metadata column.
#[inline(always)]
pub fn get_uint32(body: &[u8], field_start: usize, num_blocks: usize, block_idx: usize) -> u32 {
    let mut value = 0u32;
    for byte_idx in 0..4 {
        value |= u32::from(body[field_start + byte_idx * num_blocks + block_idx]) << (8 * byte_idx);
    }
    value
}

/// Reads a block's `u64` value from a byte-planed metadata column.
#[inline(always)]
pub fn get_uint64(body: &[u8], field_start: usize, num_blocks: usize, block_idx: usize) -> u64 {
    let mut value = 0u64;
    for byte_idx in 0..8 {
        value |= u64::from(body[field_start + byte_idx * num_blocks + block_idx]) << (8 * byte_idx);
    }
    value
}

/// Reads a block's `i64` value from a byte-planed metadata column.
#[inline(always)]
pub fn get_int64(body: &[u8], field_start: usize, num_blocks: usize, block_idx: usize) -> i64 {
    get_uint64(body, field_start, num_blocks, block_idx) as i64
}

/// Writes a block's `u64` value into a byte-planed metadata column.
#[inline(always)]
pub fn put_uint64(
    body: &mut [u8],
    field_start: usize,
    num_blocks: usize,
    block_idx: usize,
    value: u64,
) {
    for byte_idx in 0..8 {
        body[field_start + byte_idx * num_blocks + block_idx] = (value >> (8 * byte_idx)) as u8;
    }
}

/// Writes a block's `i64` value into a byte-planed metadata column.
#[inline(always)]
pub fn put_int64(
    body: &mut [u8],
    field_start: usize,
    num_blocks: usize,
    block_idx: usize,
    value: i64,
) {
    put_uint64(body, field_start, num_blocks, block_idx, value as u64);
}

// ======================================================================================
// Header parsing & encoding
// ======================================================================================

/// Parsed fields of an 8-byte block-group header.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GroupHeader {
    /// Number of blocks in the group (`0..=65535`).
    pub num_blocks: usize,
    /// Total sample count across all blocks (`0..=MAX_GROUP_SAMPLES`).
    pub num_samples: usize,
    /// `true` if residual planes are stored as 2 byte planes; `false` for 16 bit planes.
    pub byte_planes: bool,
    /// `TimeUnitCode` integer (`0` when the group has no time axis; `1..=4` when timed).
    pub time_unit: u8,
    /// `true` if `time_starts` increases and `time_steps` are divided by a `group_time_step`
    /// trailer in the last 8 bytes of the body.
    pub group_time_step: bool,
    /// Number of tagged series (`0` for an untagged group, which has no series table).
    pub num_series: usize,
}

impl GroupHeader {
    /// Returns the uncompressed header length (8, or 10 for a tagged group).
    #[inline(always)]
    pub fn header_len(&self) -> usize {
        header_len(self.num_series)
    }

    /// Returns `true` if this block group carries a time axis.
    #[inline(always)]
    pub fn has_time(&self) -> bool {
        self.time_unit != 0
    }
}

/// Parses and validates the little-endian header of a compressed block group (8 bytes untagged,
/// 10 bytes tagged).
///
/// Rejects truncated inputs, unsupported format versions, reserved header flag bits, unknown time
/// units, `group_time_step` without a time axis, tagged groups with `num_series == 0`, and
/// impossible sample counts.
pub fn parse_header(group: &[u8]) -> Result<GroupHeader, String> {
    if group.len() < HEADER_BYTES {
        return Err(format!(
            "block group of {} bytes is shorter than its {HEADER_BYTES}-byte header",
            group.len()
        ));
    }
    let version = group[0];
    let flags = group[1];
    let num_blocks = u16::from_le_bytes([group[2], group[3]]) as usize;
    let num_samples = u32::from_le_bytes([group[4], group[5], group[6], group[7]]) as usize;
    let num_series = if flags & GROUP_FLAG_SERIES != 0 {
        if group.len() < HEADER_BYTES + SERIES_HEADER_BYTES {
            return Err(format!(
                "tagged block group of {} bytes is shorter than its {}-byte header",
                group.len(),
                HEADER_BYTES + SERIES_HEADER_BYTES
            ));
        }
        let n = u16::from_le_bytes([group[8], group[9]]) as usize;
        if n == 0 {
            return Err("tagged block group header has no series".to_string());
        }
        n
    } else {
        0
    };

    if version != FORMAT_VERSION {
        return Err(format!(
            "block group format version {version} is not supported (expected {FORMAT_VERSION})"
        ));
    }
    if flags & GROUP_FLAG_RESERVED != 0 {
        return Err(
            "block group header sets reserved bits (not supported by this version)".to_string(),
        );
    }
    let time_unit = (flags & GROUP_FLAG_TIME_UNIT_MASK) >> GROUP_FLAG_TIME_UNIT_SHIFT;
    if time_unit > MAX_VALID_TIME_UNIT {
        return Err(format!(
            "block group header time unit {time_unit} is not supported (expected 0 to {MAX_VALID_TIME_UNIT})"
        ));
    }
    let max_samples = MAX_GROUP_SAMPLES.min(num_blocks.saturating_mul(MAX_BLOCK_LEN));
    if num_samples > max_samples {
        return Err(format!(
            "block group sample count {num_samples} is over {MAX_GROUP_SAMPLES} or what {num_blocks} blocks can hold"
        ));
    }
    let group_time_step = (flags & GROUP_FLAG_GROUP_TIME_STEP) != 0;
    if group_time_step && time_unit == 0 {
        return Err("block group header sets group_time_step without a time axis".to_string());
    }
    let byte_planes = (flags & GROUP_FLAG_BYTE_PLANES) != 0;
    if num_series > 0 && byte_planes {
        return Err(
            "tagged block group header must not set byte_planes (layouts live in series table)"
                .to_string(),
        );
    }
    Ok(GroupHeader {
        num_blocks,
        num_samples,
        byte_planes,
        time_unit,
        group_time_step,
        num_series,
    })
}

/// Returns the uncompressed header length for a group with `num_series` tagged series.
#[inline(always)]
pub fn header_len(num_series: usize) -> usize {
    if num_series == 0 {
        HEADER_BYTES
    } else {
        HEADER_BYTES + SERIES_HEADER_BYTES
    }
}

/// Dimensions and header flags describing a block group for encoding.
pub struct GroupShape {
    /// Number of blocks in the group (must fit in `u16` for header encoding).
    pub num_blocks: usize,
    /// Total number of samples across all blocks (must fit in `u32` for header encoding).
    pub num_samples: usize,
    /// Total number of 8-sample groups across all blocks; each bit plane is `num_plane_bytes` long.
    pub num_plane_bytes: usize,
    /// Encoded time-unit identifier (`0` means no time axis; `1..=7` identify concrete units).
    pub time_unit: u8,
    /// Whether a uint64 `group_time_step` trailer is present (valid only when `time_unit != 0`).
    pub group_time_step: bool,
    /// Number of tagged series (`0` = untagged group).
    pub num_series: usize,
    /// Series table metadata (tags and block counts) for a tagged group (`None` if untagged).
    /// Serialized during compression once per-series residual layouts are chosen.
    pub series: Option<SeriesTable>,
    /// Plane-byte offset where each series after the first begins (length `num_series - 1` when
    /// tagged; empty when untagged or single-series).
    pub series_plane_starts: Vec<usize>,
}

impl GroupShape {
    /// Returns `true` if this block group carries a time axis.
    pub fn has_time(&self) -> bool {
        self.time_unit != 0
    }

    /// Returns `true` if all counts and flags satisfy the header's field-width limits.
    pub fn fits_header(&self) -> bool {
        self.num_blocks <= u16::MAX as usize
            && self.num_samples <= u32::MAX as usize
            && self.time_unit <= MAX_TIME_UNIT
            && (!self.group_time_step || self.has_time())
            && self.num_series <= MAX_SERIES
            && self.series.as_ref().map_or(0, |t| t.tags.len()) == self.num_series
    }

    /// Returns the `[start, end)` plane-byte bounds for every series in a tagged group.
    pub fn series_plane_bounds(&self) -> Vec<(usize, usize)> {
        if self.num_series == 0 {
            return Vec::new();
        }
        let mut bounds = Vec::with_capacity(self.num_series);
        let mut start = 0usize;
        for &next in &self.series_plane_starts {
            bounds.push((start, next));
            start = next;
        }
        bounds.push((start, self.num_plane_bytes));
        bounds
    }

    /// Returns the byte offset of the residual planes within the uncompressed body.
    pub fn residual_start(&self) -> usize {
        residual_start(self.num_blocks, self.has_time())
    }

    /// Encodes the little-endian block-group header (8 bytes untagged, 10 bytes tagged).
    ///
    /// For tagged groups (`self.num_series > 0`), `byte_planes` is ignored and header bit 0 is
    /// always `0` because per-series layouts are stored in the series table.
    ///
    /// Precondition: `self.fits_header()` must be `true`.
    pub fn header(&self, byte_planes: bool) -> Vec<u8> {
        let mut header = vec![0u8; header_len(self.num_series)];
        header[0] = FORMAT_VERSION;
        header[1] = if byte_planes && self.num_series == 0 {
            GROUP_FLAG_BYTE_PLANES
        } else {
            0
        } | (self.time_unit << GROUP_FLAG_TIME_UNIT_SHIFT)
            | if self.group_time_step {
                GROUP_FLAG_GROUP_TIME_STEP
            } else {
                0
            }
            | if self.num_series > 0 {
                GROUP_FLAG_SERIES
            } else {
                0
            };
        header[2..4].copy_from_slice(&(self.num_blocks as u16).to_le_bytes());
        header[4..8].copy_from_slice(&(self.num_samples as u32).to_le_bytes());
        if self.num_series > 0 {
            header[8..10].copy_from_slice(&(self.num_series as u16).to_le_bytes());
        }
        header
    }
}

// ======================================================================================
// Body layout and size bounds
// ======================================================================================

/// Cumulative per-block offsets into a block group's flat arrays and plane fields.
///
/// Every offset vector has length `num_blocks + 1`: entry `b` is block `b`'s start offset, and
/// entry `num_blocks` is the total across all blocks.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BodyLayout {
    /// Cumulative sample counts (start index of each block's samples).
    pub sample_offsets: Vec<usize>,
    /// Cumulative 8-sample plane-byte counts in each residual bit plane.
    pub plane_byte_offsets: Vec<usize>,
    /// Cumulative plane-byte counts in each sample-code plane (only `BLOCK_FLAG_SAMPLE_CODES`).
    pub code_plane_offsets: Vec<usize>,
    /// Cumulative plane-byte counts in time residual planes 0–31 (`BLOCK_FLAG_IRREGULAR_TIME`).
    pub time_low_offsets: Vec<usize>,
    /// Cumulative plane-byte counts in time residual planes 32–63 (`BLOCK_FLAG_WIDE_TIME`).
    pub time_high_offsets: Vec<usize>,
    /// Blocks where a series begins, so the `time_starts` chain restarts there (empty when the
    /// group holds one series: the chain starts at the first non-empty block only).
    pub chain_restarts: Vec<bool>,
}

impl BodyLayout {
    /// Returns `true` if a series (and so the `time_starts` chain) begins at `block_idx`.
    #[inline(always)]
    pub fn restarts_chain(&self, block_idx: usize) -> bool {
        self.chain_restarts.get(block_idx).copied().unwrap_or(false)
    }

    /// Marks the first block of every series with `block_counts` blocks as a chain restart.
    pub fn set_series(&mut self, block_counts: &[usize]) {
        let num_blocks = self.sample_offsets.len() - 1;
        self.chain_restarts = vec![false; num_blocks];
        let mut first = 0;
        for &count in block_counts {
            if first < num_blocks {
                self.chain_restarts[first] = true;
            }
            first += count;
        }
    }

    /// Returns the total sample count across all blocks.
    #[inline(always)]
    pub fn total_samples(&self) -> usize {
        *self.sample_offsets.last().unwrap_or(&0)
    }

    /// Returns the total 8-sample plane bytes across all blocks.
    #[inline(always)]
    pub fn total_plane_bytes(&self) -> usize {
        *self.plane_byte_offsets.last().unwrap_or(&0)
    }

    /// Returns the total sample-code plane bytes across flagged blocks.
    #[inline(always)]
    pub fn total_code_plane_bytes(&self) -> usize {
        *self.code_plane_offsets.last().unwrap_or(&0)
    }

    /// Returns the total low time-residual plane bytes across irregular blocks.
    #[inline(always)]
    pub fn total_time_low_bytes(&self) -> usize {
        *self.time_low_offsets.last().unwrap_or(&0)
    }

    /// Returns the total high time-residual plane bytes across wide-time blocks.
    #[inline(always)]
    pub fn total_time_high_bytes(&self) -> usize {
        *self.time_high_offsets.last().unwrap_or(&0)
    }
}

/// Computes the `BodyLayout` for blocks with the given per-block `block_flags` and `block_sizes`.
pub fn compute_body_layout(block_flags: &[u8], block_sizes: &[i64]) -> BodyLayout {
    let num_blocks = block_sizes.len();
    let mut sample_offsets = Vec::with_capacity(num_blocks + 1);
    let mut plane_byte_offsets = Vec::with_capacity(num_blocks + 1);
    let mut code_plane_offsets = Vec::with_capacity(num_blocks + 1);
    let mut time_low_offsets = Vec::with_capacity(num_blocks + 1);
    let mut time_high_offsets = Vec::with_capacity(num_blocks + 1);

    let (mut samples, mut planes, mut codes, mut tlow, mut thigh) = (0, 0, 0, 0, 0);
    sample_offsets.push(0);
    plane_byte_offsets.push(0);
    code_plane_offsets.push(0);
    time_low_offsets.push(0);
    time_high_offsets.push(0);

    for (&flags, &size_i64) in block_flags.iter().zip(block_sizes) {
        let size = size_i64 as usize;
        let num_plane_bytes = plane_byte_count(size);
        samples += size;
        planes += num_plane_bytes;
        if flags & BLOCK_FLAG_SAMPLE_CODES != 0 {
            codes += num_plane_bytes;
        }
        if flags & BLOCK_FLAG_IRREGULAR_TIME != 0 {
            tlow += num_plane_bytes;
        }
        if flags & BLOCK_FLAG_WIDE_TIME != 0 {
            thigh += num_plane_bytes;
        }
        sample_offsets.push(samples);
        plane_byte_offsets.push(planes);
        code_plane_offsets.push(codes);
        time_low_offsets.push(tlow);
        time_high_offsets.push(thigh);
    }

    BodyLayout {
        sample_offsets,
        plane_byte_offsets,
        code_plane_offsets,
        time_low_offsets,
        time_high_offsets,
        chain_restarts: Vec::new(),
    }
}

/// Reads `block_sizes` from the byte-planed metadata columns of `body` and computes `BodyLayout`.
///
/// Precondition: `body.len() >= (BYTES_PER_FLAGS + BYTES_PER_SIZE) * num_blocks`.
pub fn read_body_layout(body: &[u8], num_blocks: usize) -> (Vec<i64>, BodyLayout) {
    let sizes_start = block_sizes_start(num_blocks);
    let mut block_sizes = Vec::with_capacity(num_blocks);
    for block_idx in 0..num_blocks {
        block_sizes.push(i64::from(get_uint16(
            body,
            sizes_start,
            num_blocks,
            block_idx,
        )));
    }
    let layout = compute_body_layout(&body[..num_blocks], &block_sizes);
    (block_sizes, layout)
}

/// Computes the byte length of an uncompressed body excluding optional trailers
/// (`escaped_values` and `group_time_step`).
pub fn body_byte_size(num_blocks: usize, layout: &BodyLayout, has_time: bool) -> usize {
    let mut size = num_blocks * METADATA_BYTES_PER_BLOCK;
    size += layout.total_plane_bytes() * RESIDUAL_BYTES_PER_PLANE_BYTE;
    size += layout.total_code_plane_bytes() * BITS_PER_SAMPLE_CODE;
    if has_time {
        size += num_blocks * TIME_BYTES_PER_BLOCK;
        size += (layout.total_time_low_bytes() + layout.total_time_high_bytes()) * TIME_LOW_PLANES;
    }
    size
}

/// Computes tight `(min_bytes, max_bytes)` bounds on the total uncompressed body length, including
/// any escaped values and optional `group_time_step` trailer.
///
/// Used by decoders to validate the zstd frame content size before allocating or decompressing.
pub fn body_size_bounds(
    num_blocks: usize,
    num_samples: usize,
    has_time: bool,
    num_series: usize,
) -> (usize, usize) {
    let columns =
        num_blocks * (METADATA_BYTES_PER_BLOCK + if has_time { TIME_BYTES_PER_BLOCK } else { 0 });
    let (min_table, max_table) = series_table_bounds(num_series);
    let min_plane_bytes = plane_byte_count(num_samples);
    let max_plane_bytes = num_samples
        .min((num_samples + (SAMPLES_PER_PLANE_BYTE - 1) * num_blocks) / SAMPLES_PER_PLANE_BYTE);
    let mut max_bytes_per_plane_byte = RESIDUAL_BYTES_PER_PLANE_BYTE + BITS_PER_SAMPLE_CODE;
    if has_time {
        max_bytes_per_plane_byte += 2 * TIME_LOW_PLANES;
    }
    let min_size = min_table + columns + min_plane_bytes * RESIDUAL_BYTES_PER_PLANE_BYTE;
    let max_size = max_table
        + columns
        + max_plane_bytes * max_bytes_per_plane_byte
        + BYTES_PER_ESCAPED_VALUE * num_samples
        + if has_time { GROUP_TIME_STEP_BYTES } else { 0 };
    (min_size, max_size)
}

// ======================================================================================
// Group-wide time step scaling
// ======================================================================================

/// Computes the greatest common divisor of two `u64` values via Euclid's algorithm.
#[inline(always)]
fn gcd64(mut a: u64, mut b: u64) -> u64 {
    while b != 0 {
        let r = a % b;
        a = b;
        b = r;
    }
    a
}

/// Computes the group-wide GCD across all non-empty blocks' stored `time_starts` increases
/// (excluding each series' first non-empty block's absolute start) and `time_steps`.
///
/// Returns `0` if all inspected values are `0`.
pub fn group_time_step(body: &[u8], layout: &BodyLayout) -> u64 {
    let sample_offsets = &layout.sample_offsets;
    let num_blocks = sample_offsets.len() - 1;
    let starts_col = time_starts_start(num_blocks);
    let steps_col = time_steps_start(num_blocks);
    let mut step = 0u64;
    let mut seen_nonempty = false;
    for block_idx in 0..num_blocks {
        if layout.restarts_chain(block_idx) {
            seen_nonempty = false;
        }
        if sample_offsets[block_idx + 1] == sample_offsets[block_idx] {
            continue;
        }
        if seen_nonempty {
            step = gcd64(step, get_uint64(body, starts_col, num_blocks, block_idx));
        }
        seen_nonempty = true;
        step = gcd64(step, get_uint64(body, steps_col, num_blocks, block_idx));
        if step == 1 {
            break;
        }
    }
    step
}

/// Divides (`divide == true`, encoding) or multiplies (`divide == false`, decoding) a body's
/// stored `time_starts` increases and `time_steps` by `step` in place.
///
/// Returns `false` if multiplying back would overflow `u64` (corrupt input).
pub fn scale_time_columns(body: &mut [u8], layout: &BodyLayout, step: u64, divide: bool) -> bool {
    let sample_offsets = &layout.sample_offsets;
    let num_blocks = sample_offsets.len() - 1;
    let starts_col = time_starts_start(num_blocks);
    let steps_col = time_steps_start(num_blocks);
    let max_multiplicand = u64::MAX / step;
    let mut seen_nonempty = false;
    for block_idx in 0..num_blocks {
        if layout.restarts_chain(block_idx) {
            seen_nonempty = false;
        }
        if sample_offsets[block_idx + 1] == sample_offsets[block_idx] {
            continue;
        }
        for (field_start, is_scaled) in [(starts_col, seen_nonempty), (steps_col, true)] {
            if !is_scaled {
                continue;
            }
            let value = get_uint64(body, field_start, num_blocks, block_idx);
            let scaled = if divide {
                value / step
            } else {
                if value > max_multiplicand {
                    return false;
                }
                value * step
            };
            put_uint64(body, field_start, num_blocks, block_idx, scaled);
        }
        seen_nonempty = true;
    }
    true
}

// ======================================================================================
// Columnar inputs for untimed encoding
// ======================================================================================

/// Validated columnar inputs for a block group without a time axis, together with prefix-sum
/// offsets for each block.
///
/// Each offset vector has length `num_blocks + 1`: entry `b` is block `b`'s starting index, and
/// entry `num_blocks` is the grand total across all blocks.
pub struct BlockColumns<'a> {
    /// Group dimensions derived from the validated columns.
    pub shape: GroupShape,
    /// Per-block bitmask flags (`num_blocks` entries).
    pub block_flags: &'a [u8],
    /// Per-block sample counts (`num_blocks` entries, each in `0..=u16::MAX`).
    pub block_sizes: &'a [i64],
    /// Per-block base-10/base-2 grid exponents (`num_blocks` entries).
    pub grid_exponents: &'a [i64],
    /// Per-block quantization grid scales (`num_blocks` entries).
    pub grid_scales: &'a [i64],
    /// Per-block integer anchor values (`num_blocks` entries).
    pub block_anchors: &'a [i64],
    /// Concatenated signed 16-bit residuals across all blocks (`num_samples` entries).
    pub residuals: &'a [i16],
    /// Concatenated 2-bit sample codes across all blocks (`num_samples` entries).
    pub sample_codes: &'a [u8],
    /// Escaped float64 values in block order, appended to the body trailer.
    pub escaped_values: &'a [f64],
    /// Prefix sums of `block_sizes`, indexing into `residuals` and `sample_codes`.
    pub sample_offsets: Vec<usize>,
    /// Prefix sums of per-block 8-sample group counts, indexing into each residual plane.
    pub plane_byte_offsets: Vec<usize>,
    /// Prefix sums of 8-sample group counts for blocks with `BLOCK_FLAG_SAMPLE_CODES` set.
    pub code_offsets: Vec<usize>,
}

impl<'a> BlockColumns<'a> {
    /// Validates columnar block-group inputs (without a time axis) and computes per-block prefix
    /// offsets.
    ///
    /// Returns an `Err` if slice lengths disagree, `num_blocks` exceeds `u16::MAX`, or any block
    /// size is outside `0..=u16::MAX`.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        block_flags: &'a [u8],
        block_sizes: &'a [i64],
        grid_exponents: &'a [i64],
        grid_scales: &'a [i64],
        block_anchors: &'a [i64],
        residuals: &'a [i16],
        sample_codes: &'a [u8],
        escaped_values: &'a [f64],
    ) -> Result<Self, String> {
        // Validate per-block column lengths, accumulate prefix offsets for samples, residual
        // 8-sample groups, and coded-block groups, then verify per-sample array lengths match.
        let num_blocks = block_flags.len();
        let mismatch = || "rows don't match the layout".to_string();

        // Reject block counts that overflow the header or mismatched per-block metadata columns.
        if num_blocks > u16::MAX as usize
            || block_sizes.len() != num_blocks
            || grid_exponents.len() != num_blocks
            || grid_scales.len() != num_blocks
            || block_anchors.len() != num_blocks
        {
            return Err(mismatch());
        }

        let mut sample_offsets = vec![0usize; num_blocks + 1];
        let mut plane_byte_offsets = vec![0usize; num_blocks + 1];
        let mut code_offsets = vec![0usize; num_blocks + 1];

        for block_idx in 0..num_blocks {
            if !(0..=u16::MAX as i64).contains(&block_sizes[block_idx]) {
                return Err(mismatch());
            }
            let size = block_sizes[block_idx] as usize;
            // Each block's residuals are padded to whole 8-sample groups (1 plane byte each).
            let plane_bytes = plane_byte_count(size);
            let has_codes = block_flags[block_idx] & BLOCK_FLAG_SAMPLE_CODES != 0;
            sample_offsets[block_idx + 1] = sample_offsets[block_idx] + size;
            plane_byte_offsets[block_idx + 1] = plane_byte_offsets[block_idx] + plane_bytes;
            code_offsets[block_idx + 1] =
                code_offsets[block_idx] + if has_codes { plane_bytes } else { 0 };
        }

        let num_samples = sample_offsets[num_blocks];
        if residuals.len() != num_samples || sample_codes.len() != num_samples {
            return Err(mismatch());
        }

        let shape = GroupShape {
            num_blocks,
            num_samples,
            num_plane_bytes: plane_byte_offsets[num_blocks],
            time_unit: 0,
            group_time_step: false,
            num_series: 0,
            series: None,
            series_plane_starts: Vec::new(),
        };
        Ok(BlockColumns {
            shape,
            block_flags,
            block_sizes,
            grid_exponents,
            grid_scales,
            block_anchors,
            residuals,
            sample_codes,
            escaped_values,
            sample_offsets,
            plane_byte_offsets,
            code_offsets,
        })
    }
}

// ======================================================================================
// Series table (tagged groups)
// ======================================================================================

/// Tags, block counts, and per-series residual layouts of a tagged block group, in stored order.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SeriesTable {
    /// Each series' tag (unique, 1..=`MAX_TAG_BYTES` UTF-8 bytes, no NUL).
    pub tags: Vec<String>,
    /// Each series' block count; series `s` owns the next `block_counts[s]` blocks.
    pub block_counts: Vec<usize>,
    /// Each series' residual layout (`true` = 2 byte planes, `false` = 16 bit planes).
    /// Empty before compression chooses layouts; length `tags.len()` on decoded groups.
    pub byte_planes: Vec<bool>,
}

/// Returns the byte length of the packed `series_layouts` bitmask for `num_series` series.
#[inline(always)]
pub fn series_layout_bytes(num_series: usize) -> usize {
    num_series.div_ceil(SAMPLES_PER_PLANE_BYTE)
}

/// Returns `(min, max)` uncompressed byte sizes of a series table with `num_series` series.
pub fn series_table_bounds(num_series: usize) -> (usize, usize) {
    // block counts (uint16) + layout bitmask (ceil(n/8)) + each tag's bytes and NUL terminator
    let layouts = series_layout_bytes(num_series);
    (
        num_series * (BYTES_PER_SIZE + 2) + layouts,
        num_series * (BYTES_PER_SIZE + MAX_TAG_BYTES + 1) + layouts,
    )
}

/// Checks one tag: 1..=`MAX_TAG_BYTES` bytes and no NUL.
pub fn check_tag(tag: &str) -> Result<(), String> {
    if tag.is_empty() || tag.len() > MAX_TAG_BYTES {
        return Err(format!(
            "a series tag is 1 to {MAX_TAG_BYTES} UTF-8 bytes, got {} ({tag:?})",
            tag.len()
        ));
    }
    if tag.as_bytes().contains(&0) {
        return Err(format!("series tag {tag:?} contains a NUL byte"));
    }
    Ok(())
}

impl SeriesTable {
    /// Constructs a `SeriesTable` with tags and block counts (before per-series layouts are
    /// chosen by compression).
    pub fn new(tags: Vec<String>, block_counts: Vec<usize>) -> Self {
        Self {
            tags,
            block_counts,
            byte_planes: Vec::new(),
        }
    }

    /// Serializes the table with explicit per-series `byte_planes` layouts:
    /// `series_block_counts` (uint16, byte-planed), `series_layouts` (LSB-first bitmask,
    /// `ceil(n / 8)` bytes, zero-padded), then each tag's UTF-8 bytes followed by `0x00`.
    pub fn to_bytes_with_layouts(&self, byte_planes: &[bool]) -> Vec<u8> {
        let n = self.block_counts.len();
        debug_assert_eq!(byte_planes.len(), n);
        let layouts_len = series_layout_bytes(n);
        let mut out = vec![0u8; BYTES_PER_SIZE * n + layouts_len];
        for (s, &count) in self.block_counts.iter().enumerate() {
            out[s] = count as u8;
            out[n + s] = (count >> 8) as u8;
        }
        let layouts_start = BYTES_PER_SIZE * n;
        for (s, &is_byte) in byte_planes.iter().enumerate() {
            if is_byte {
                out[layouts_start + (s / SAMPLES_PER_PLANE_BYTE)] |=
                    1u8 << (s % SAMPLES_PER_PLANE_BYTE);
            }
        }
        for tag in &self.tags {
            out.extend_from_slice(tag.as_bytes());
            out.push(0);
        }
        out
    }

    /// Serializes the table using `self.byte_planes`.
    pub fn to_bytes(&self) -> Vec<u8> {
        self.to_bytes_with_layouts(&self.byte_planes)
    }

    /// Computes `[start, end)` plane-byte bounds for each series given `layout.plane_byte_offsets`.
    pub fn plane_bounds(&self, plane_byte_offsets: &[usize]) -> Vec<(usize, usize)> {
        let mut bounds = Vec::with_capacity(self.block_counts.len());
        let mut block = 0usize;
        for &count in &self.block_counts {
            let start = plane_byte_offsets[block];
            block += count;
            let end = plane_byte_offsets[block];
            bounds.push((start, end));
        }
        bounds
    }

    /// Parses and validates a series table at the start of `body`; returns the table and its
    /// byte length.
    pub fn parse(
        body: &[u8],
        num_series: usize,
        num_blocks: usize,
    ) -> Result<(Self, usize), String> {
        let counts_len = BYTES_PER_SIZE * num_series;
        let layouts_len = series_layout_bytes(num_series);
        let fixed_len = counts_len + layouts_len;
        if body.len() < fixed_len {
            return Err("block group body is shorter than its series table".to_string());
        }
        let block_counts: Vec<usize> = (0..num_series)
            .map(|s| body[s] as usize | (body[num_series + s] as usize) << 8)
            .collect();
        if block_counts.iter().sum::<usize>() != num_blocks {
            return Err(format!(
                "series block counts add up to {}, not the group's {num_blocks} blocks",
                block_counts.iter().sum::<usize>()
            ));
        }
        let layouts = &body[counts_len..fixed_len];
        let rem = num_series % SAMPLES_PER_PLANE_BYTE;
        if rem != 0 && (layouts[layouts_len - 1] >> rem) != 0 {
            return Err("series table layout bitmask has non-zero padding bits".to_string());
        }
        let byte_planes: Vec<bool> = (0..num_series)
            .map(|s| {
                ((layouts[s / SAMPLES_PER_PLANE_BYTE] >> (s % SAMPLES_PER_PLANE_BYTE)) & 1) != 0
            })
            .collect();
        let mut tags = Vec::with_capacity(num_series);
        let mut seen = std::collections::HashSet::with_capacity(num_series);
        let mut pos = fixed_len;
        for _ in 0..num_series {
            let rest = &body[pos..body.len().min(pos + MAX_TAG_BYTES + 1)];
            let len = rest
                .iter()
                .position(|&b| b == 0)
                .ok_or("series tag is unterminated or longer than 255 bytes")?;
            let tag = std::str::from_utf8(&rest[..len])
                .map_err(|_| "series tag is not valid UTF-8".to_string())?;
            check_tag(tag)?;
            if !seen.insert(tag) {
                return Err(format!("series tag {tag:?} appears twice"));
            }
            tags.push(tag.to_string());
            pos += len + 1;
        }
        Ok((
            SeriesTable {
                tags,
                block_counts,
                byte_planes,
            },
            pos,
        ))
    }
}
