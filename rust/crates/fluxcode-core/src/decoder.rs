// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Garry Boyer
//! Block-group decompression, validation, and decoding.
//!
//! Parses the 8-byte header, validates the zstd content size against tight format bounds,
//! decompresses the zstd frame with a thread-local `DCtx`, unscales any `group_time_step`
//! trailer, validates per-block metadata columns (flags, exponents, scales, anchors), and decodes
//! all blocks' values and optional timestamps.

use std::cell::RefCell;
use std::fmt;

use zstd_safe::DCtx;

use crate::bitpacking::{unshuffle_residual_block, unzigzag};
use crate::escapes::{count_block_escapes, restore_exception_samples, unpack_escaped_values};
use crate::extreme_magnitudes::{dequantize_pow2_wide_exponent, pow2_exact, E_WIDE};
use crate::format::{
    block_anchors_start, body_byte_size, body_size_bounds, get_int16, get_int64, get_uint32,
    grid_exponents_start, grid_scales_start, parse_header, read_body_layout, residual_start,
    sample_code_planes_start, scale_time_columns, scale_valid, BodyLayout, SeriesTable,
    BLOCK_FLAG_DECIMAL, BLOCK_FLAG_IRREGULAR_TIME, BLOCK_FLAG_ORDER, BLOCK_FLAG_RESERVED,
    BLOCK_FLAG_SAMPLE_CODES, BLOCK_FLAG_SCALED, BLOCK_FLAG_WIDE_TIME, BYTES_PER_ESCAPED_VALUE,
    BYTES_PER_FLAGS, BYTES_PER_SIZE, E_MAX, E_MIN, GROUP_TIME_STEP_BYTES, INDEX_LIMIT, P_MAX,
    P_MIN, RESIDUAL_BYTES_PER_PLANE_BYTE, SAMPLES_PER_PLANE_BYTE, SCALE_MASK, SCALE_SHIFT,
};
use crate::time::{expand_times, read_time_columns, read_time_residuals};

/// Exact IEEE-754 float64 powers of ten `10^0` through `10^22`.
const POW10: [f64; 23] = [
    1e0, 1e1, 1e2, 1e3, 1e4, 1e5, 1e6, 1e7, 1e8, 1e9, 1e10, 1e11, 1e12, 1e13, 1e14, 1e15, 1e16,
    1e17, 1e18, 1e19, 1e20, 1e21, 1e22,
];

thread_local! {
    /// Reusable per-thread zstd decompression context, avoiding repeated workspace allocations
    /// across frames (matching `python-zstandard`'s decompressor reuse).
    static DCTX: RefCell<DCtx<'static>> = RefCell::new(DCtx::create());
}

/// Error returned when decompressing, validating, or decoding a block group fails.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DecodeError {
    /// Wire-format or structural corruption (maps to Python `ValueError`).
    InvalidFormat(String),
    /// Zstandard frame corruption or decompression failure (maps to Python `zstandard.ZstdError`).
    Zstd(String),
}

impl fmt::Display for DecodeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            DecodeError::InvalidFormat(msg) | DecodeError::Zstd(msg) => f.write_str(msg),
        }
    }
}

impl std::error::Error for DecodeError {}

/// Fully decoded block group returned by `decode_group`.
#[derive(Debug, Clone)]
pub struct DecodedGroup {
    /// Reconstructed float64 samples across all blocks in order.
    pub values: Vec<f64>,
    /// Optional reconstructed `i64` timestamp ticks (`None` when the group has no time axis).
    pub times: Option<Vec<i64>>,
    /// Encoded `TimeUnitCode` (`0` when untimed; `1..=4` when timed).
    pub time_unit: u8,
    /// Per-block sample counts (`i64`, summing to `values.len()`).
    pub block_sizes: Vec<i64>,
    /// Series tags and block counts of a tagged group (`None` if untagged).
    pub series: Option<SeriesTable>,
}

/// Per-block metadata validation failure.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ColumnValidationError {
    /// A block sets reserved or incompatible flag bits.
    InvalidFlags(usize),
    /// A block's quantization exponent is outside the valid range for its grid type.
    InvalidExponent(usize),
    /// A block's anchor is non-finite (power-of-two) or outside `(-2^52, 2^52)` (decimal/scaled).
    InvalidAnchor(usize),
    /// An unscaled block has a non-zero scale, or a scaled block's `(exponent, N, D)` is invalid.
    InvalidScale(usize),
}

/// Decodes signed 16-bit residuals (stored in `i32`) from zigzagged low and high byte slices.
pub fn unzigzag_bytes(low_bytes: &[u8], high_bytes: &[u8], out_residuals: &mut [i32]) {
    for ((&lo, &hi), out) in low_bytes
        .iter()
        .zip(high_bytes.iter())
        .zip(out_residuals.iter_mut())
    {
        *out = i32::from(unzigzag(lo, hi));
    }
}

/// Reconstructs signed 16-bit grid indices by integrating residuals mod `2^16` in place.
///
/// Applies `order` (`0..=3`) successive modular prefix sums and sign-extends the final result
/// into `[-32768, 32767]`.
pub fn integrate_residuals(residuals_in_out: &mut [i32], order: u8) {
    match order {
        0 => {}
        1 => {
            let mut sum1 = 0u16;
            for r in residuals_in_out.iter_mut() {
                sum1 = sum1.wrapping_add(*r as u16);
                *r = i32::from(sum1 as i16);
            }
        }
        2 => {
            let mut sum1 = 0u16;
            let mut sum2 = 0u16;
            for r in residuals_in_out.iter_mut() {
                sum1 = sum1.wrapping_add(*r as u16);
                sum2 = sum2.wrapping_add(sum1);
                *r = i32::from(sum2 as i16);
            }
        }
        _ => {
            let mut sum1 = 0u16;
            let mut sum2 = 0u16;
            let mut sum3 = 0u16;
            for r in residuals_in_out.iter_mut() {
                sum1 = sum1.wrapping_add(*r as u16);
                sum2 = sum2.wrapping_add(sum1);
                sum3 = sum3.wrapping_add(sum2);
                *r = i32::from(sum3 as i16);
            }
        }
    }
}

/// Reconstructs float64 samples on a power-of-two grid: `anchor + q * 2^quant_exp`.
///
/// Delegates to `dequantize_pow2_wide_exponent` when `quant_exp >= E_WIDE` to avoid intermediate
/// overflow near `DBL_MAX`.
pub fn dequantize_pow2(
    quantized_samples: &[i32],
    anchor: f64,
    quant_exp: i16,
    out_samples: &mut [f64],
) {
    if quant_exp >= E_WIDE {
        dequantize_pow2_wide_exponent(quantized_samples, anchor, quant_exp, out_samples);
        return;
    }
    let step_size = pow2_exact(i32::from(quant_exp));
    for (&q, out) in quantized_samples.iter().zip(out_samples.iter_mut()) {
        *out = anchor + f64::from(q) * step_size;
    }
}

/// Reconstructs float64 samples on an exact decimal grid: `(anchor_index + q) * 10^decimal_exp`.
///
/// Uses a single IEEE-754 division by `10^-decimal_exp` (for negative exponents) or multiplication
/// by `10^decimal_exp` (for non-negative exponents) so every result is the nearest float64 to the
/// exact decimal value.
pub fn dequantize_decimal(
    quantized_samples: &[i32],
    anchor_index: i64,
    decimal_exp: i16,
    out_samples: &mut [f64],
) {
    if decimal_exp < 0 {
        let divisor = POW10[(-decimal_exp) as usize];
        for (&q, out) in quantized_samples.iter().zip(out_samples.iter_mut()) {
            *out = (anchor_index + i64::from(q)) as f64 / divisor;
        }
    } else {
        let multiplier = POW10[decimal_exp as usize];
        for (&q, out) in quantized_samples.iter().zip(out_samples.iter_mut()) {
            *out = (anchor_index + i64::from(q)) as f64 * multiplier;
        }
    }
}

/// Reconstructs float64 samples on a scaled rational grid:
/// `(anchor_index + scale_num * q) * B^exponent / scale_den`.
pub fn dequantize_scaled(
    quantized_samples: &[i32],
    anchor_index: i64,
    scale_num: u32,
    scale_den: u32,
    exponent: i16,
    decimal: bool,
    out_samples: &mut [f64],
) {
    let num = i64::from(scale_num);
    if decimal {
        let divisor = f64::from(scale_den) * POW10[(-exponent) as usize];
        for (&q, out) in quantized_samples.iter().zip(out_samples.iter_mut()) {
            *out = (anchor_index + num * i64::from(q)) as f64 / divisor;
        }
    } else {
        let scale = pow2_exact(i32::from(exponent));
        let den = f64::from(scale_den);
        for (&q, out) in quantized_samples.iter().zip(out_samples.iter_mut()) {
            *out = ((anchor_index + num * i64::from(q)) as f64 * scale) / den;
        }
    }
}

/// Validates per-block flags, exponents, scales, and anchors across all blocks in `body`.
pub fn validate_body_columns(
    body: &[u8],
    sample_offsets: &[usize],
    has_time: bool,
) -> Result<(), ColumnValidationError> {
    let num_blocks = sample_offsets.len() - 1;
    let exponents_col = grid_exponents_start(num_blocks);
    let scales_col = grid_scales_start(num_blocks);
    let anchors_col = block_anchors_start(num_blocks);

    for block_idx in 0..num_blocks {
        let flags = body[block_idx];
        let exponent = get_int16(body, exponents_col, num_blocks, block_idx);
        let anchor_bits = get_int64(body, anchors_col, num_blocks, block_idx);
        let scale = get_uint32(body, scales_col, num_blocks, block_idx);

        if sample_offsets[block_idx + 1] == sample_offsets[block_idx] {
            // Empty blocks must store zero in all metadata columns.
            if flags != 0 {
                return Err(ColumnValidationError::InvalidFlags(block_idx));
            }
            if exponent != 0 {
                return Err(ColumnValidationError::InvalidExponent(block_idx));
            }
            if scale != 0 {
                return Err(ColumnValidationError::InvalidScale(block_idx));
            }
            if anchor_bits != 0 {
                return Err(ColumnValidationError::InvalidAnchor(block_idx));
            }
            continue;
        }

        // Reserved bit 7 must be 0; irregular time requires a time axis; wide time requires
        // irregular time.
        let irregular_time = (flags & BLOCK_FLAG_IRREGULAR_TIME) != 0;
        if (flags & BLOCK_FLAG_RESERVED) != 0 || (irregular_time && !has_time) {
            return Err(ColumnValidationError::InvalidFlags(block_idx));
        }
        if (flags & BLOCK_FLAG_WIDE_TIME) != 0 && !irregular_time {
            return Err(ColumnValidationError::InvalidFlags(block_idx));
        }

        if (flags & BLOCK_FLAG_SCALED) != 0 {
            if !scale_valid(
                (flags & BLOCK_FLAG_DECIMAL) != 0,
                exponent,
                scale & SCALE_MASK,
                scale >> SCALE_SHIFT,
            ) {
                return Err(ColumnValidationError::InvalidScale(block_idx));
            }
            if !(-INDEX_LIMIT + 1..INDEX_LIMIT).contains(&anchor_bits) {
                return Err(ColumnValidationError::InvalidAnchor(block_idx));
            }
            continue;
        }
        if scale != 0 {
            return Err(ColumnValidationError::InvalidScale(block_idx));
        }
        if (flags & BLOCK_FLAG_DECIMAL) != 0 {
            if !(P_MIN..=P_MAX).contains(&exponent) {
                return Err(ColumnValidationError::InvalidExponent(block_idx));
            }
            if !(-INDEX_LIMIT + 1..INDEX_LIMIT).contains(&anchor_bits) {
                return Err(ColumnValidationError::InvalidAnchor(block_idx));
            }
        } else if !(E_MIN..=E_MAX).contains(&exponent) {
            return Err(ColumnValidationError::InvalidExponent(block_idx));
        } else if !f64::from_bits(anchor_bits as u64).is_finite() {
            return Err(ColumnValidationError::InvalidAnchor(block_idx));
        }
    }
    Ok(())
}

/// Decodes all blocks in `block_ids` of a validated uncompressed body into `out_samples`.
///
/// For untagged groups (`series == None`), `byte_planes` selects the layout of the entire residual
/// region. For tagged groups (`series == Some(table)`), each series' layout is read from
/// `table.byte_planes`, with byte-plane series packed first (`16 * p_byte` bytes) followed by
/// bit-plane series (`16 * p_bit` bytes).
#[allow(clippy::too_many_arguments)]
pub fn decode_blocks(
    body: &[u8],
    layout: &BodyLayout,
    block_ids: &[usize],
    out_samples: &mut [f64],
    byte_planes: bool,
    series: Option<&SeriesTable>,
    has_time: bool,
    escaped_values: &[f64],
    escape_offsets: &[usize],
) {
    let num_blocks = layout.sample_offsets.len() - 1;
    let total_plane_bytes = layout.total_plane_bytes();
    let total_code_plane_bytes = layout.total_code_plane_bytes();

    let max_plane_bytes = block_ids
        .iter()
        .map(|&b| layout.plane_byte_offsets[b + 1] - layout.plane_byte_offsets[b])
        .max()
        .unwrap_or(0);

    let mut scratch_low = vec![0u8; SAMPLES_PER_PLANE_BYTE * max_plane_bytes];
    let mut scratch_high = vec![0u8; SAMPLES_PER_PLANE_BYTE * max_plane_bytes];
    let mut scratch_residuals = vec![0i32; SAMPLES_PER_PLANE_BYTE * max_plane_bytes];

    let res_start = residual_start(num_blocks, has_time);
    let res_end = res_start + RESIDUAL_BYTES_PER_PLANE_BYTE * total_plane_bytes;
    let residual_region = &body[res_start..res_end];

    // Map each block to `(is_byte_plane, local_plane_offset)` when tagged; untagged groups use
    // `byte_planes` and `layout.plane_byte_offsets` directly with zero extra allocation.
    let (p_byte, p_bit, block_locs): (usize, usize, Vec<(bool, usize)>) =
        if let Some(table) = series {
            let mut locs = Vec::with_capacity(num_blocks);
            let mut byte_off = 0usize;
            let mut bit_off = 0usize;
            let mut block_idx = 0usize;
            for (&count, &is_byte) in table.block_counts.iter().zip(table.byte_planes.iter()) {
                for _ in 0..count {
                    let p_b = layout.plane_byte_offsets[block_idx + 1]
                        - layout.plane_byte_offsets[block_idx];
                    if is_byte {
                        locs.push((true, byte_off));
                        byte_off += p_b;
                    } else {
                        locs.push((false, bit_off));
                        bit_off += p_b;
                    }
                    block_idx += 1;
                }
            }
            (byte_off, bit_off, locs)
        } else if byte_planes {
            (total_plane_bytes, 0, Vec::new())
        } else {
            (0, total_plane_bytes, Vec::new())
        };

    let (byte_section, bit_section) =
        residual_region.split_at(RESIDUAL_BYTES_PER_PLANE_BYTE * p_byte);
    let (byte_low_plane, byte_high_plane) = byte_section.split_at(SAMPLES_PER_PLANE_BYTE * p_byte);

    let code_start = sample_code_planes_start(num_blocks, total_plane_bytes, has_time);
    let code_plane0 = &body[code_start..code_start + total_code_plane_bytes];
    let code_plane1 =
        &body[code_start + total_code_plane_bytes..code_start + 2 * total_code_plane_bytes];

    let exponents_col = grid_exponents_start(num_blocks);
    let scales_col = grid_scales_start(num_blocks);
    let anchors_col = block_anchors_start(num_blocks);

    for &block_idx in block_ids {
        let first_sample = layout.sample_offsets[block_idx];
        let block_len = layout.sample_offsets[block_idx + 1] - first_sample;
        if block_len == 0 {
            continue;
        }
        let flags = body[block_idx];
        let exponent = get_int16(body, exponents_col, num_blocks, block_idx);
        let anchor_bits = get_int64(body, anchors_col, num_blocks, block_idx);

        let block_residuals = &mut scratch_residuals[..block_len];
        let block_out = &mut out_samples[first_sample..first_sample + block_len];

        let (block_is_byte, plane_off) = if block_locs.is_empty() {
            (byte_planes, layout.plane_byte_offsets[block_idx])
        } else {
            block_locs[block_idx]
        };

        if block_is_byte {
            let sample_start = SAMPLES_PER_PLANE_BYTE * plane_off;
            unzigzag_bytes(
                &byte_low_plane[sample_start..sample_start + block_len],
                &byte_high_plane[sample_start..sample_start + block_len],
                block_residuals,
            );
        } else {
            let block_plane_bytes =
                layout.plane_byte_offsets[block_idx + 1] - layout.plane_byte_offsets[block_idx];
            unshuffle_residual_block(
                bit_section,
                p_bit,
                plane_off,
                block_plane_bytes,
                &mut scratch_low,
                &mut scratch_high,
            );
            unzigzag_bytes(
                &scratch_low[..block_len],
                &scratch_high[..block_len],
                block_residuals,
            );
        }

        integrate_residuals(block_residuals, flags & BLOCK_FLAG_ORDER);

        if (flags & BLOCK_FLAG_SCALED) != 0 {
            let scale = get_uint32(body, scales_col, num_blocks, block_idx);
            dequantize_scaled(
                block_residuals,
                anchor_bits,
                scale & SCALE_MASK,
                scale >> SCALE_SHIFT,
                exponent,
                (flags & BLOCK_FLAG_DECIMAL) != 0,
                block_out,
            );
        } else if (flags & BLOCK_FLAG_DECIMAL) != 0 {
            dequantize_decimal(block_residuals, anchor_bits, exponent, block_out);
        } else {
            dequantize_pow2(
                block_residuals,
                f64::from_bits(anchor_bits as u64),
                exponent,
                block_out,
            );
        }

        if (flags & BLOCK_FLAG_SAMPLE_CODES) != 0 {
            restore_exception_samples(
                code_plane0,
                code_plane1,
                layout.code_plane_offsets[block_idx],
                &escaped_values[escape_offsets[block_idx]..escape_offsets[block_idx + 1]],
                block_out,
            );
        }
    }
}

/// A decompressed and structurally validated block group ready for decoding or binary splicing.
#[derive(Debug, Clone)]
pub struct ParsedGroup {
    /// Uncompressed body bytes (with any `group_time_step` already unscaled and stripped).
    pub body: Vec<u8>,
    /// Parsed 8-byte group header (`group_time_step` cleared after unscaling).
    pub header: crate::format::GroupHeader,
    /// Per-block sample counts (`i64`, length `header.num_blocks`).
    pub block_sizes: Vec<i64>,
    /// Cumulative section offsets into `body`.
    pub layout: BodyLayout,
    /// Escaped float64 values unpacked from the body trailer.
    pub escaped_values: Vec<f64>,
    /// Cumulative per-block offset array into `escaped_values` (length `num_blocks + 1`).
    pub escape_offsets: Vec<usize>,
    /// Series tags and block counts of a tagged group (`None` if untagged); the table itself is
    /// stripped from `body`.
    pub series: Option<SeriesTable>,
}

impl ParsedGroup {
    /// Returns `true` if this block group carries a time axis.
    #[inline(always)]
    pub fn has_time(&self) -> bool {
        self.header.has_time()
    }

    /// Returns the per-block flags slice stored at the front of `self.body`.
    #[inline(always)]
    pub fn block_flags(&self) -> &[u8] {
        &self.body[..self.header.num_blocks]
    }
}

/// Parses the header, decompresses the zstd frame, unscales any `group_time_step` trailer,
/// verifies exact byte length and escape counts, and validates all per-block metadata columns.
pub fn decompress_body(payload: &[u8]) -> Result<ParsedGroup, DecodeError> {
    let mut header = parse_header(payload).map_err(DecodeError::InvalidFormat)?;
    let num_blocks = header.num_blocks;
    let num_samples = header.num_samples;
    let has_time = header.has_time();

    let frame = &payload[header.header_len()..];
    let content_size = match zstd_safe::get_frame_content_size(frame) {
        Ok(Some(size)) => size,
        Ok(None) => {
            return Err(DecodeError::InvalidFormat(
                "block group's zstd frame doesn't record its content size".to_string(),
            ));
        }
        Err(_) => {
            return Err(DecodeError::Zstd(
                "could not determine content size in frame header".to_string(),
            ));
        }
    };

    let (smallest, largest) =
        body_size_bounds(num_blocks, num_samples, has_time, header.num_series);
    if content_size < smallest as u64 || content_size > largest as u64 {
        return Err(DecodeError::InvalidFormat(format!(
            "block group body of {content_size} bytes doesn't fit {num_blocks} blocks of {num_samples} samples"
        )));
    }
    let content_size = content_size as usize;

    let mut body = vec![0u8; content_size];
    let written = DCTX.with(|cell| {
        let mut dctx = cell.borrow_mut();
        dctx.decompress(&mut body, frame)
            .map_err(|code| DecodeError::Zstd(zstd_safe::get_error_name(code).to_string()))
    })?;
    if written != content_size {
        return Err(DecodeError::Zstd(format!(
            "decompressed size {written} did not match frame content size {content_size}"
        )));
    }

    let series = if header.num_series > 0 {
        let (table, table_len) = SeriesTable::parse(&body, header.num_series, num_blocks)
            .map_err(DecodeError::InvalidFormat)?;
        body.drain(..table_len);
        Some(table)
    } else {
        None
    };
    if body.len() < num_blocks * (BYTES_PER_FLAGS + BYTES_PER_SIZE) {
        return Err(DecodeError::InvalidFormat(
            "block group body is shorter than its block metadata".to_string(),
        ));
    }
    let (block_sizes, mut layout) = read_body_layout(&body, num_blocks);
    if let Some(table) = &series {
        layout.set_series(&table.block_counts);
    }

    if header.group_time_step {
        let min_size = body_byte_size(num_blocks, &layout, has_time) + GROUP_TIME_STEP_BYTES;
        let step = if body.len() >= min_size {
            u64::from_le_bytes(
                body[body.len() - GROUP_TIME_STEP_BYTES..]
                    .try_into()
                    .unwrap(),
            )
        } else {
            0
        };
        let truncated_len = body.len().saturating_sub(GROUP_TIME_STEP_BYTES);
        body.truncate(truncated_len);
        if step < 2 || !scale_time_columns(&mut body, &layout, step, false) {
            return Err(DecodeError::InvalidFormat(
                "block group's group_time_step is under 2 or overflows its time columns (corrupt block group)"
                    .to_string(),
            ));
        }
        header.group_time_step = false;
    }

    if layout.total_samples() != num_samples {
        return Err(DecodeError::InvalidFormat(format!(
            "block group's block sizes add up to {}, not its {num_samples} samples",
            layout.total_samples()
        )));
    }

    let fields_size = body_byte_size(num_blocks, &layout, has_time);
    let bad_body_len = || {
        DecodeError::InvalidFormat(format!(
            "block group body of {} bytes doesn't match its blocks' sizes, flags and codes",
            body.len()
        ))
    };
    if body.len() < fields_size {
        return Err(bad_body_len());
    }
    let escape_offsets = count_block_escapes(&body, &layout, has_time).ok_or_else(bad_body_len)?;
    let total_escapes = *escape_offsets.last().unwrap_or(&0);
    if body.len() - fields_size != BYTES_PER_ESCAPED_VALUE * total_escapes {
        return Err(bad_body_len());
    }
    let escaped_values = unpack_escaped_values(&body, fields_size, total_escapes);

    if let Err(err) = validate_body_columns(&body, &layout.sample_offsets, has_time) {
        let msg = match err {
            ColumnValidationError::InvalidFlags(b) => format!(
                "block {b}: block flags {:#04x} sets reserved bits (not supported by this version)",
                body[b]
            ),
            ColumnValidationError::InvalidExponent(b) => {
                format!("block {b}: parameter out of range (corrupt block group)")
            }
            ColumnValidationError::InvalidAnchor(b) => {
                format!("block {b}: anchor out of range (corrupt block group)")
            }
            ColumnValidationError::InvalidScale(b) => {
                format!("block {b}: grid scale invalid for its grid (corrupt block group)")
            }
        };
        return Err(DecodeError::InvalidFormat(msg));
    }

    Ok(ParsedGroup {
        body,
        header,
        block_sizes,
        layout,
        escaped_values,
        escape_offsets,
        series,
    })
}

/// Decompresses, validates, and decodes a complete compressed block group (8-byte header + zstd
/// frame).
pub fn decode_group(payload: &[u8]) -> Result<DecodedGroup, DecodeError> {
    let parsed = decompress_body(payload)?;
    let num_blocks = parsed.header.num_blocks;
    let num_samples = parsed.header.num_samples;
    let has_time = parsed.has_time();

    let block_ids: Vec<usize> = (0..num_blocks).collect();
    let mut values = vec![0.0f64; num_samples];
    decode_blocks(
        &parsed.body,
        &parsed.layout,
        &block_ids,
        &mut values,
        parsed.header.byte_planes,
        parsed.series.as_ref(),
        has_time,
        &parsed.escaped_values,
        &parsed.escape_offsets,
    );

    let times = if has_time {
        let mut time_starts = vec![0i64; num_blocks];
        let mut time_steps = vec![0i64; num_blocks];
        let mut time_refs = vec![0u64; num_blocks];
        read_time_columns(
            &parsed.body,
            &parsed.layout,
            &mut time_starts,
            &mut time_steps,
            &mut time_refs,
        )
        .map_err(|e| DecodeError::InvalidFormat(e.message()))?;

        let mut time_residuals = vec![0u64; num_samples];
        read_time_residuals(
            &parsed.body,
            &parsed.layout,
            &block_ids,
            &mut time_residuals,
        );

        let mut ticks = vec![0i64; num_samples];
        expand_times(
            parsed.block_flags(),
            &parsed.layout.sample_offsets,
            &time_starts,
            &time_steps,
            &time_refs,
            &time_residuals,
            &block_ids,
            &mut ticks,
        )
        .map_err(|e| DecodeError::InvalidFormat(e.message()))?;
        Some(ticks)
    } else {
        None
    };

    Ok(DecodedGroup {
        values,
        times,
        time_unit: parsed.header.time_unit,
        block_sizes: parsed.block_sizes,
        series: parsed.series,
    })
}
