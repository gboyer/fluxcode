// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Garry Boyer
//! Packing columnar block-group data into uncompressed bodies, converting between byte-plane and
//! bit-plane residual layouts, and evaluating the residual-width layout heuristic.

use crate::format::{
    block_anchors_start, block_sizes_start, grid_exponents_start, grid_scales_start,
    plane_byte_count, residual_start, BlockColumns, BIT_PLANES, BLOCK_FLAG_SAMPLE_CODES,
    BYTES_PER_ANCHOR, BYTES_PER_ESCAPED_VALUE, BYTES_PER_EXPONENT, BYTES_PER_SCALE, BYTES_PER_SIZE,
    CODE_BYTES_PER_PLANE_BYTE, METADATA_BYTES_PER_BLOCK, RESIDUAL_BYTES_PER_PLANE_BYTE,
    SAMPLES_PER_PLANE_BYTE,
};
use crate::planes::{self, transpose_8x8_bits};

/// Maps a signed 16-bit residual to an unsigned 16-bit integer ordered by magnitude
/// (`0 -> 0, -1 -> 1, 1 -> 2, -2 -> 3, ...`) so small-magnitude residuals have leading zero bits.
#[inline(always)]
pub fn zigzag(residual: i16) -> u16 {
    ((residual << 1) ^ (residual >> 15)) as u16
}

/// Inverse of `zigzag`: decodes a signed 16-bit residual from its low and high zigzag bytes.
#[inline(always)]
pub fn unzigzag(low: u8, high: u8) -> i16 {
    let encoded = u16::from(low) | (u16::from(high) << 8);
    ((encoded >> 1) ^ (encoded & 1).wrapping_neg()) as i16
}

/// Extracts one sample's 2-bit exception code from a pair of sample-code plane bytes.
#[inline(always)]
pub fn unpack_sample_code(plane0_byte: u8, plane1_byte: u8, bit_idx: usize) -> u8 {
    ((plane0_byte >> bit_idx) & 1) | (((plane1_byte >> bit_idx) & 1) << 1)
}

/// Reconstructs a single block's zigzagged low and high byte arrays from 16 residual bit planes.
///
/// `bit_planes` holds the 16 bit planes of the entire group with row stride `total_plane_bytes`.
/// Unpacks `block_plane_bytes` consecutive 8-sample groups starting at `plane_byte_offset` into
/// `out_low[..8 * block_plane_bytes]` and `out_high[..8 * block_plane_bytes]`.
pub fn unshuffle_residual_block(
    bit_planes: &[u8],
    total_plane_bytes: usize,
    plane_byte_offset: usize,
    block_plane_bytes: usize,
    out_low: &mut [u8],
    out_high: &mut [u8],
) {
    planes::unpack_bit_planes_range(
        bit_planes,
        total_plane_bytes,
        plane_byte_offset,
        block_plane_bytes,
        out_low,
        out_high,
        true,
    );
}

/// Unpacks a block's 2-bit sample exception codes from `(plane0, plane1)` into `out_codes`.
///
/// `plane0` and `plane1` are the two code-plane slices starting at the block's code-plane offset.
pub fn unpack_sample_codes(plane0: &[u8], plane1: &[u8], out_codes: &mut [u8]) {
    for (group_idx, group_out) in out_codes.chunks_mut(SAMPLES_PER_PLANE_BYTE).enumerate() {
        let p0 = plane0[group_idx];
        let p1 = plane1[group_idx];
        for (bit_idx, out) in group_out.iter_mut().enumerate() {
            *out = unpack_sample_code(p0, p1, bit_idx);
        }
    }
}

/// Gathers 8 bytes from `planes[row_start..row_start + 8]` at column `col` (with row stride
/// `stride`) and bit-transposes the resulting 8×8 matrix.
#[inline(always)]
fn gather_8_bit_planes(planes: &[u8], stride: usize, row_start: usize, col: usize) -> u64 {
    let mut bytes = [0u8; 8];
    for (bit_idx, dst) in bytes.iter_mut().enumerate() {
        *dst = planes[(row_start + bit_idx) * stride + col];
    }
    transpose_8x8_bits(u64::from_le_bytes(bytes))
}

/// Finds the number of active byte levels (`0..=8`) in a block's partial trailing plane byte,
/// masking off padding bits past `num_valid`.
#[allow(clippy::too_many_arguments)]
fn count_active_tail_bytes(
    time_low_planes: &[u8],
    time_low_stride: usize,
    time_low_offset: usize,
    time_high_planes: &[u8],
    time_high_stride: usize,
    time_high_offset: Option<usize>,
    num_plane_bytes: usize,
    num_valid: usize,
) -> usize {
    let valid_mask = ((1u16 << num_valid) - 1) as u8;
    let mut num_levels = if time_high_offset.is_some() { 8 } else { 4 };
    let tail_group = num_plane_bytes - 1;
    while num_levels > 0 {
        let byte_idx = num_levels - 1;
        let (planes, stride, row_start, col) = if byte_idx < 4 {
            (
                time_low_planes,
                time_low_stride,
                8 * byte_idx,
                time_low_offset + tail_group,
            )
        } else {
            (
                time_high_planes,
                time_high_stride,
                8 * (byte_idx - 4),
                time_high_offset.unwrap() + tail_group,
            )
        };
        let mut level_bits = 0u8;
        for bit_idx in 0..8 {
            level_bits |= planes[(row_start + bit_idx) * stride + col];
        }
        if level_bits & valid_mask != 0 {
            break;
        }
        num_levels -= 1;
    }
    num_levels
}

/// Reconstructs an irregular block's zigzagged `u64` time residuals from the low (0–31) and
/// optional high (32–63) time-residual bit planes.
///
/// `time_high_offset` is `Some(offset)` when `BLOCK_FLAG_WIDE_TIME` is set, and `None` otherwise.
#[allow(clippy::too_many_arguments)]
pub fn unshuffle_time_residuals(
    time_low_planes: &[u8],
    time_low_stride: usize,
    time_low_offset: usize,
    time_high_planes: &[u8],
    time_high_stride: usize,
    time_high_offset: Option<usize>,
    out_time_residuals: &mut [u64],
) {
    let num_samples = out_time_residuals.len();
    if num_samples == 0 {
        return;
    }
    let num_full_groups = num_samples / SAMPLES_PER_PLANE_BYTE;
    let num_plane_bytes = plane_byte_count(num_samples);
    let remainder = num_samples % SAMPLES_PER_PLANE_BYTE;

    let num_tail_bytes = if remainder != 0 {
        count_active_tail_bytes(
            time_low_planes,
            time_low_stride,
            time_low_offset,
            time_high_planes,
            time_high_stride,
            time_high_offset,
            num_plane_bytes,
            remainder,
        )
    } else {
        0
    };

    // Scan downward from the top byte level to skip all-zero upper planes.
    let mut num_active_bytes = if time_high_offset.is_some() { 8 } else { 4 };
    while num_active_bytes > num_tail_bytes {
        let byte_idx = num_active_bytes - 1;
        let (planes, stride, row_start, col_offset) = if byte_idx < 4 {
            (
                time_low_planes,
                time_low_stride,
                8 * byte_idx,
                time_low_offset,
            )
        } else {
            (
                time_high_planes,
                time_high_stride,
                8 * (byte_idx - 4),
                time_high_offset.unwrap(),
            )
        };
        let mut level_nonzero = false;
        for bit_idx in 0..8 {
            let row = (row_start + bit_idx) * stride + col_offset;
            if planes[row..row + num_full_groups].iter().any(|&b| b != 0) {
                level_nonzero = true;
                break;
            }
        }
        if level_nonzero {
            break;
        }
        num_active_bytes -= 1;
    }

    // Zero output once if any upper byte levels are skipped.
    out_time_residuals.fill(0);

    for byte_idx in 0..num_active_bytes {
        let shift = 8 * byte_idx;
        let (planes, stride, row_start, col_offset) = if byte_idx < 4 {
            (
                time_low_planes,
                time_low_stride,
                8 * byte_idx,
                time_low_offset,
            )
        } else {
            (
                time_high_planes,
                time_high_stride,
                8 * (byte_idx - 4),
                time_high_offset.unwrap(),
            )
        };
        for group_idx in 0..num_full_groups {
            let transposed = gather_8_bit_planes(planes, stride, row_start, col_offset + group_idx)
                .to_le_bytes();
            let base = SAMPLES_PER_PLANE_BYTE * group_idx;
            for sample_offset in 0..SAMPLES_PER_PLANE_BYTE {
                out_time_residuals[base + sample_offset] |=
                    u64::from(transposed[sample_offset]) << shift;
            }
        }
        if remainder != 0 {
            let transposed =
                gather_8_bit_planes(planes, stride, row_start, col_offset + num_plane_bytes - 1)
                    .to_le_bytes();
            let base = SAMPLES_PER_PLANE_BYTE * num_full_groups;
            for sample_offset in 0..remainder {
                out_time_residuals[base + sample_offset] |=
                    u64::from(transposed[sample_offset]) << shift;
            }
        }
    }
}

/// Writes the low `num_bytes` little-endian bytes of `value` for `block_idx` into a byte-planed
/// metadata column starting at `field_start`.
///
/// Byte `k` of `value` is placed at `field_start + k * num_blocks + block_idx` so all blocks'
/// byte `k` values are contiguous.
fn put_byte_planed(
    body: &mut [u8],
    field_start: usize,
    num_blocks: usize,
    block_idx: usize,
    value: i64,
    num_bytes: usize,
) {
    for byte_idx in 0..num_bytes {
        body[field_start + byte_idx * num_blocks + block_idx] = (value >> (8 * byte_idx)) as u8;
    }
}

/// Builds the uncompressed byte-plane body for a block group without a time axis.
///
/// The returned buffer contains, in order: per-block metadata columns, zigzagged residuals split
/// into a low and a high byte plane (each block zero-padded to whole 8-sample groups), 2-bit
/// sample-code planes for flagged blocks, and byte-planed escaped float64 values.
pub fn write_body(columns: &BlockColumns) -> Vec<u8> {
    // Compute exact section byte lengths, allocate a zeroed buffer (so partial 8-sample group
    // padding is already zero), then populate each section through disjoint mutable slices.
    let (num_blocks, num_plane_bytes) = (columns.shape.num_blocks, columns.shape.num_plane_bytes);
    let num_code_plane_bytes = columns.code_offsets[num_blocks];
    let residuals_start = METADATA_BYTES_PER_BLOCK * num_blocks;
    let residual_bytes = RESIDUAL_BYTES_PER_PLANE_BYTE * num_plane_bytes;
    let code_bytes = CODE_BYTES_PER_PLANE_BYTE * num_code_plane_bytes;
    let escaped_bytes = BYTES_PER_ESCAPED_VALUE * columns.escaped_values.len();

    let mut body = vec![0u8; residuals_start + residual_bytes + code_bytes + escaped_bytes];
    write_metadata_columns(columns, &mut body);
    let (residual_planes, tail) = body[residuals_start..].split_at_mut(residual_bytes);
    let (code_planes, escape_planes) = tail.split_at_mut(code_bytes);
    write_residual_planes(columns, residual_planes);
    write_sample_code_planes(columns, code_planes, num_code_plane_bytes);
    write_escaped_values(columns.escaped_values, escape_planes);
    body
}

/// Writes escaped IEEE 754 float64 values in byte-planed order (all byte 0s, ..., all byte 7s)
/// into `escape_planes`.
///
/// Precondition: `escape_planes.len() == BYTES_PER_ESCAPED_VALUE * escaped_values.len()`.
pub fn write_escaped_values(escaped_values: &[f64], escape_planes: &mut [u8]) {
    // Scatter each float64's 8 little-endian bytes across the 8 contiguous byte planes so zstd
    // sees correlated sign/exponent bytes grouped together.
    let num_escaped = escaped_values.len();
    if num_escaped == 0 {
        return;
    }
    for (idx, &val) in escaped_values.iter().enumerate() {
        let bits = val.to_bits();
        for byte_idx in 0..BYTES_PER_ESCAPED_VALUE {
            escape_planes[byte_idx * num_escaped + idx] = (bits >> (8 * byte_idx)) as u8;
        }
    }
}

/// Writes the five per-block metadata columns (flags, block sizes, grid exponents, grid scales,
/// and block anchors) into the leading section of `body`.
fn write_metadata_columns(columns: &BlockColumns, body: &mut [u8]) {
    // Compute the starting offset of each multi-byte column once, then transpose each block's
    // metadata fields into their respective byte planes.
    let num_blocks = columns.shape.num_blocks;
    let (sizes_start, exponents_start, scales_start, anchors_start) = (
        block_sizes_start(num_blocks),
        grid_exponents_start(num_blocks),
        grid_scales_start(num_blocks),
        block_anchors_start(num_blocks),
    );
    for block_idx in 0..num_blocks {
        body[block_idx] = columns.block_flags[block_idx];
        put_byte_planed(
            body,
            sizes_start,
            num_blocks,
            block_idx,
            columns.block_sizes[block_idx],
            BYTES_PER_SIZE,
        );
        put_byte_planed(
            body,
            exponents_start,
            num_blocks,
            block_idx,
            columns.grid_exponents[block_idx],
            BYTES_PER_EXPONENT,
        );
        put_byte_planed(
            body,
            scales_start,
            num_blocks,
            block_idx,
            columns.grid_scales[block_idx],
            BYTES_PER_SCALE,
        );
        put_byte_planed(
            body,
            anchors_start,
            num_blocks,
            block_idx,
            columns.block_anchors[block_idx],
            BYTES_PER_ANCHOR,
        );
    }
}

/// Writes zigzag-encoded 16-bit residuals into `residual_planes` as a low byte plane followed by
/// a high byte plane.
///
/// Precondition: `residual_planes` is zero-initialized and has length
/// `RESIDUAL_BYTES_PER_PLANE_BYTE * columns.shape.num_plane_bytes`. Trailing padding slots in each
/// block's final 8-sample group remain zero.
fn write_residual_planes(columns: &BlockColumns, residual_planes: &mut [u8]) {
    // Split the residual buffer into its two equal-length byte planes, then write each block's
    // zigzagged low and high bytes at its 8-sample-aligned plane offset.
    let (low_plane, high_plane) =
        residual_planes.split_at_mut(SAMPLES_PER_PLANE_BYTE * columns.shape.num_plane_bytes);
    for block_idx in 0..columns.shape.num_blocks {
        let first_sample = columns.sample_offsets[block_idx];
        let block_len = columns.block_sizes[block_idx] as usize;
        // Align each block to a whole 8-sample boundary so bit-plane transposition never mixes
        // samples from different blocks in the same plane byte.
        let plane_start = SAMPLES_PER_PLANE_BYTE * columns.plane_byte_offsets[block_idx];
        let low_bytes = &mut low_plane[plane_start..plane_start + block_len];
        let high_bytes = &mut high_plane[plane_start..plane_start + block_len];
        let block_residuals = &columns.residuals[first_sample..first_sample + block_len];
        for ((&residual, low), high) in block_residuals.iter().zip(low_bytes).zip(high_bytes) {
            let zigzagged = zigzag(residual);
            *low = zigzagged as u8;
            *high = (zigzagged >> 8) as u8;
        }
    }
}

/// Writes the 2-bit sample codes of blocks with `BLOCK_FLAG_SAMPLE_CODES` set into `code_planes`
/// as two bit planes (plane 0 = low bit, plane 1 = high bit).
///
/// Precondition: `code_planes.len() == CODE_BYTES_PER_PLANE_BYTE * num_code_plane_bytes`.
fn write_sample_code_planes(
    columns: &BlockColumns,
    code_planes: &mut [u8],
    num_code_plane_bytes: usize,
) {
    // Iterate over flagged blocks, chunking each block's per-sample codes into 8-sample groups
    // and packing each group into one byte of plane 0 and one byte of plane 1.
    let (plane0, plane1) = code_planes.split_at_mut(num_code_plane_bytes);
    for block_idx in 0..columns.shape.num_blocks {
        if columns.block_flags[block_idx] & BLOCK_FLAG_SAMPLE_CODES == 0 {
            continue;
        }
        let first_sample = columns.sample_offsets[block_idx];
        let block_codes = &columns.sample_codes
            [first_sample..first_sample + columns.block_sizes[block_idx] as usize];
        for (group_idx, group_codes) in block_codes.chunks(SAMPLES_PER_PLANE_BYTE).enumerate() {
            let (byte0, byte1) = pack_eight_sample_codes(group_codes);
            plane0[columns.code_offsets[block_idx] + group_idx] = byte0;
            plane1[columns.code_offsets[block_idx] + group_idx] = byte1;
        }
    }
}

/// Packs a block's 2-bit sample exception codes into two bit planes (`plane0` and `plane1`)
/// starting at `plane_byte_offset`.
pub fn pack_sample_codes(
    sample_codes: &[u8],
    plane0: &mut [u8],
    plane1: &mut [u8],
    plane_byte_offset: usize,
) {
    for (group_idx, group_codes) in sample_codes.chunks(SAMPLES_PER_PLANE_BYTE).enumerate() {
        let (byte0, byte1) = pack_eight_sample_codes(group_codes);
        plane0[plane_byte_offset + group_idx] = byte0;
        plane1[plane_byte_offset + group_idx] = byte1;
    }
}

/// Packs up to 8 two-bit sample codes into `(plane0_byte, plane1_byte)`.
///
/// Bit `j` of `plane0_byte` is bit 0 of `group_codes[j]`, and bit `j` of `plane1_byte` is bit 1.
/// Missing entries in a partial final group (< 8 samples) are zero-padded.
fn pack_eight_sample_codes(group_codes: &[u8]) -> (u8, u8) {
    // Load the 1–8 code bytes into a zero-padded 8-byte word and reuse the 8×8 bit transpose:
    // byte 0 of the transpose collects every code's bit 0, and byte 1 collects every code's bit 1.
    let mut word = [0u8; SAMPLES_PER_PLANE_BYTE];
    word[..group_codes.len()].copy_from_slice(group_codes);
    let transposed = transpose_8x8_bits(u64::from_le_bytes(word));
    (transposed as u8, (transposed >> 8) as u8)
}

/// Packs a block's zigzagged `u64` time residuals into the low (0–31) and optional high (32–63)
/// time-residual bit planes.
///
/// Only byte levels up to the highest set bit of any residual are written; callers must zero the
/// target planes beforehand so unwritten upper planes remain zero.
#[allow(clippy::too_many_arguments)]
pub fn shuffle_time_residuals(
    time_residuals: &[u64],
    time_low_planes: &mut [u8],
    time_low_stride: usize,
    time_low_offset: usize,
    time_high_planes: &mut [u8],
    time_high_stride: usize,
    time_high_offset: usize,
) {
    let num_samples = time_residuals.len();
    if num_samples == 0 {
        return;
    }
    let num_full_groups = num_samples / SAMPLES_PER_PLANE_BYTE;
    let num_plane_bytes = plane_byte_count(num_samples);
    let all_bits = time_residuals.iter().copied().fold(0u64, |acc, v| acc | v);
    let mut num_active_bytes = 0usize;
    while num_active_bytes < 8 && (all_bits >> (8 * num_active_bytes)) != 0 {
        num_active_bytes += 1;
    }
    let mut scratch_tail = [0u64; SAMPLES_PER_PLANE_BYTE];
    if num_plane_bytes > num_full_groups {
        let tail_start = SAMPLES_PER_PLANE_BYTE * num_full_groups;
        scratch_tail[..num_samples - tail_start].copy_from_slice(&time_residuals[tail_start..]);
    }
    for byte_idx in 0..num_active_bytes {
        let shift = 8 * byte_idx;
        let (planes, stride, row_start, col_offset) = if byte_idx < 4 {
            (
                &mut *time_low_planes,
                time_low_stride,
                8 * byte_idx,
                time_low_offset,
            )
        } else {
            (
                &mut *time_high_planes,
                time_high_stride,
                8 * (byte_idx - 4),
                time_high_offset,
            )
        };
        for group_idx in 0..num_full_groups {
            let base = SAMPLES_PER_PLANE_BYTE * group_idx;
            let mut lane = [0u8; SAMPLES_PER_PLANE_BYTE];
            for (dst, &val) in lane.iter_mut().zip(&time_residuals[base..base + 8]) {
                *dst = (val >> shift) as u8;
            }
            let transposed = transpose_8x8_bits(u64::from_le_bytes(lane)).to_le_bytes();
            for (bit_idx, &byte) in transposed.iter().enumerate() {
                planes[(row_start + bit_idx) * stride + col_offset + group_idx] = byte;
            }
        }
        if num_plane_bytes > num_full_groups {
            let mut lane = [0u8; SAMPLES_PER_PLANE_BYTE];
            for (dst, &val) in lane.iter_mut().zip(scratch_tail.iter()) {
                *dst = (val >> shift) as u8;
            }
            let transposed = transpose_8x8_bits(u64::from_le_bytes(lane)).to_le_bytes();
            for (bit_idx, &byte) in transposed.iter().enumerate() {
                planes[(row_start + bit_idx) * stride + col_offset + num_full_groups] = byte;
            }
        }
    }
}

/// Converts a bit-plane uncompressed body into the equivalent byte-plane body.
///
/// Copies the metadata/time prefix and code/time-residual/escaped-value suffix verbatim, and
/// transposes the residual region from 16 bit planes into 2 byte planes via the SIMD-accelerated
/// transposer.
pub fn to_byte_planes(
    bit_body: &[u8],
    num_blocks: usize,
    num_plane_bytes: usize,
    has_time: bool,
) -> Vec<u8> {
    let start = residual_start(num_blocks, has_time);
    let end = start + RESIDUAL_BYTES_PER_PLANE_BYTE * num_plane_bytes;
    let mut byte_body = bit_body.to_vec();
    if num_plane_bytes > 0 {
        let (low_plane, high_plane) =
            byte_body[start..end].split_at_mut(SAMPLES_PER_PLANE_BYTE * num_plane_bytes);
        planes::unpack_bit_planes_range(
            &bit_body[start..end],
            num_plane_bytes,
            0,
            num_plane_bytes,
            low_plane,
            high_plane,
            true,
        );
    }
    byte_body
}

/// Converts a byte-plane uncompressed body into the equivalent bit-plane body.
///
/// Copies the metadata/time prefix and code/escaped-value suffix verbatim, and transposes the
/// residual region from 2 byte planes into 16 bit planes.
pub fn to_bit_planes(
    byte_body: &[u8],
    num_blocks: usize,
    num_plane_bytes: usize,
    has_time: bool,
) -> Vec<u8> {
    // Copy non-residual sections unchanged, then transpose the residual region's low and high
    // byte planes into 16 bit planes via the SIMD-accelerated transposer.
    let start = residual_start(num_blocks, has_time);
    let end = start + RESIDUAL_BYTES_PER_PLANE_BYTE * num_plane_bytes;
    let mut bit_body = vec![0u8; byte_body.len()];
    bit_body[..start].copy_from_slice(&byte_body[..start]);
    bit_body[end..].copy_from_slice(&byte_body[end..]);
    let (low_plane, high_plane) =
        byte_body[start..end].split_at(SAMPLES_PER_PLANE_BYTE * num_plane_bytes);
    planes::pack_bit_planes(
        low_plane,
        high_plane,
        &mut bit_body[start..end],
        num_plane_bytes,
        true,
    );
    bit_body
}

/// Counts padded residual slots in `(low, high)` whose zigzagged residual is at least `2^bit`,
/// and reports whether every residual in the slice is zero.
///
/// Precondition: `low.len() == high.len()` and `bit <= 8`.
pub fn wide_residual_slice(low: &[u8], high: &[u8], bit: u32) -> (usize, bool) {
    debug_assert_eq!(low.len(), high.len());
    debug_assert!(bit <= 8);
    let low_mask = ((0xFFu32 << bit) & 0xFF) as u8;
    let mut wide = 0usize;
    let mut any_nonzero = 0u8;
    for (&lo, &hi) in low.iter().zip(high.iter()) {
        any_nonzero |= lo | hi;
        wide += usize::from(((lo & low_mask) | hi) != 0);
    }
    (wide, any_nonzero == 0)
}

/// Returns the fraction of padded residual slots in a byte-plane body whose zigzagged residual is
/// at least `2^bit` (returns `0.0` when `num_plane_bytes == 0`).
///
/// Precondition: `bit <= 8` (so any non-zero high byte automatically satisfies the threshold).
pub fn wide_residual_fraction(
    body: &[u8],
    num_blocks: usize,
    num_plane_bytes: usize,
    has_time: bool,
    bit: u32,
) -> f64 {
    if num_plane_bytes == 0 {
        return 0.0;
    }
    let start = residual_start(num_blocks, has_time);
    let planes = &body[start..start + BIT_PLANES * num_plane_bytes];
    let (low_plane, high_plane) = planes.split_at(SAMPLES_PER_PLANE_BYTE * num_plane_bytes);
    let (wide_slots, _) = wide_residual_slice(low_plane, high_plane, bit);
    wide_slots as f64 / (SAMPLES_PER_PLANE_BYTE * num_plane_bytes) as f64
}

/// Packs a byte-plane body into a mixed residual layout where each series in `series_bounds` uses
/// either 2 byte planes (`series_byte_planes[s] == true`) or 16 bit planes (`false`).
///
/// The residual section (still `16 * total_plane_bytes` bytes) stores:
/// 1. `byte_low` (`8 * p_byte` bytes) then `byte_high` (`8 * p_byte` bytes) for byte-plane series;
/// 2. 16 bit planes (`16 * p_bit` bytes) for bit-plane series.
///
/// Returns `(packed_body, p_byte, p_bit)`.
pub fn pack_mixed_residuals(
    byte_body: &[u8],
    res_start: usize,
    total_plane_bytes: usize,
    series_bounds: &[(usize, usize)],
    series_byte_planes: &[bool],
) -> (Vec<u8>, usize, usize) {
    debug_assert_eq!(series_bounds.len(), series_byte_planes.len());
    let mut p_byte = 0usize;
    let mut p_bit = 0usize;
    for (&(a, b), &is_byte) in series_bounds.iter().zip(series_byte_planes) {
        if is_byte {
            p_byte += b - a;
        } else {
            p_bit += b - a;
        }
    }
    debug_assert_eq!(p_byte + p_bit, total_plane_bytes);

    let res_end = res_start + RESIDUAL_BYTES_PER_PLANE_BYTE * total_plane_bytes;
    if p_bit == 0 {
        return (byte_body.to_vec(), p_byte, 0);
    }

    let mut out = vec![0u8; byte_body.len()];
    out[..res_start].copy_from_slice(&byte_body[..res_start]);
    out[res_end..].copy_from_slice(&byte_body[res_end..]);

    let (src_low, src_high) =
        byte_body[res_start..res_end].split_at(SAMPLES_PER_PLANE_BYTE * total_plane_bytes);

    if p_byte == 0 {
        planes::pack_bit_planes(src_low, src_high, &mut out[res_start..res_end], p_bit, true);
        return (out, 0, p_bit);
    }

    let mut bit_low = vec![0u8; SAMPLES_PER_PLANE_BYTE * p_bit];
    let mut bit_high = vec![0u8; SAMPLES_PER_PLANE_BYTE * p_bit];
    let (byte_section, bit_section) =
        out[res_start..res_end].split_at_mut(RESIDUAL_BYTES_PER_PLANE_BYTE * p_byte);
    let (dst_low, dst_high) = byte_section.split_at_mut(SAMPLES_PER_PLANE_BYTE * p_byte);

    let mut at_byte = 0usize;
    let mut at_bit = 0usize;
    for (&(a, b), &is_byte) in series_bounds.iter().zip(series_byte_planes) {
        let len = SAMPLES_PER_PLANE_BYTE * (b - a);
        if len == 0 {
            continue;
        }
        let src_off = SAMPLES_PER_PLANE_BYTE * a;
        if is_byte {
            dst_low[at_byte..at_byte + len].copy_from_slice(&src_low[src_off..src_off + len]);
            dst_high[at_byte..at_byte + len].copy_from_slice(&src_high[src_off..src_off + len]);
            at_byte += len;
        } else {
            bit_low[at_bit..at_bit + len].copy_from_slice(&src_low[src_off..src_off + len]);
            bit_high[at_bit..at_bit + len].copy_from_slice(&src_high[src_off..src_off + len]);
            at_bit += len;
        }
    }
    planes::pack_bit_planes(&bit_low, &bit_high, bit_section, p_bit, true);
    (out, p_byte, p_bit)
}

/// Converts a mixed-plane tagged body back into canonical byte-plane order (all series in stored
/// order across `[low_plane, high_plane]`).
pub fn to_byte_planes_mixed(
    body: &[u8],
    num_blocks: usize,
    total_plane_bytes: usize,
    has_time: bool,
    series_bounds: &[(usize, usize)],
    series_byte_planes: &[bool],
) -> Vec<u8> {
    debug_assert_eq!(series_bounds.len(), series_byte_planes.len());
    let mut p_byte = 0usize;
    let mut p_bit = 0usize;
    for (&(a, b), &is_byte) in series_bounds.iter().zip(series_byte_planes) {
        if is_byte {
            p_byte += b - a;
        } else {
            p_bit += b - a;
        }
    }
    debug_assert_eq!(p_byte + p_bit, total_plane_bytes);
    if p_bit == 0 {
        return body.to_vec();
    }
    if p_byte == 0 {
        return to_byte_planes(body, num_blocks, total_plane_bytes, has_time);
    }

    let res_start = residual_start(num_blocks, has_time);
    let res_end = res_start + RESIDUAL_BYTES_PER_PLANE_BYTE * total_plane_bytes;
    let mut out = vec![0u8; body.len()];
    out[..res_start].copy_from_slice(&body[..res_start]);
    out[res_end..].copy_from_slice(&body[res_end..]);

    let (byte_section, bit_section) =
        body[res_start..res_end].split_at(RESIDUAL_BYTES_PER_PLANE_BYTE * p_byte);
    let (src_byte_low, src_byte_high) = byte_section.split_at(SAMPLES_PER_PLANE_BYTE * p_byte);
    let mut bit_low = vec![0u8; SAMPLES_PER_PLANE_BYTE * p_bit];
    let mut bit_high = vec![0u8; SAMPLES_PER_PLANE_BYTE * p_bit];
    planes::unpack_bit_planes(bit_section, &mut bit_low, &mut bit_high, p_bit, true);

    let (dst_low, dst_high) =
        out[res_start..res_end].split_at_mut(SAMPLES_PER_PLANE_BYTE * total_plane_bytes);
    let mut at_byte = 0usize;
    let mut at_bit = 0usize;
    for (&(a, b), &is_byte) in series_bounds.iter().zip(series_byte_planes) {
        let len = SAMPLES_PER_PLANE_BYTE * (b - a);
        if len == 0 {
            continue;
        }
        let dst_off = SAMPLES_PER_PLANE_BYTE * a;
        if is_byte {
            dst_low[dst_off..dst_off + len].copy_from_slice(&src_byte_low[at_byte..at_byte + len]);
            dst_high[dst_off..dst_off + len]
                .copy_from_slice(&src_byte_high[at_byte..at_byte + len]);
            at_byte += len;
        } else {
            dst_low[dst_off..dst_off + len].copy_from_slice(&bit_low[at_bit..at_bit + len]);
            dst_high[dst_off..dst_off + len].copy_from_slice(&bit_high[at_bit..at_bit + len]);
            at_bit += len;
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn zigzag_unzigzag_roundtrip_exhaustive() {
        assert_eq!(zigzag(0), 0);
        assert_eq!(zigzag(-1), 1);
        assert_eq!(zigzag(1), 2);
        assert_eq!(zigzag(-2), 3);
        assert_eq!(zigzag(i16::MIN), 65_535);
        for v in i16::MIN..=i16::MAX {
            let z = zigzag(v);
            assert_eq!(unzigzag(z as u8, (z >> 8) as u8), v);
        }
    }

    #[test]
    fn sample_codes_pack_unpack_all_tail_lengths() {
        for len in (0..=25).chain([255, 256, 257]) {
            let codes: Vec<u8> = (0..len).map(|i| ((i * 3 + 1) & 3) as u8).collect();
            let nbytes = plane_byte_count(len);
            let mut p0 = vec![0u8; nbytes + 4];
            let mut p1 = vec![0u8; nbytes + 4];
            let offset = 2;
            pack_sample_codes(&codes, &mut p0, &mut p1, offset);
            let mut decoded = vec![0u8; len];
            unpack_sample_codes(&p0[offset..], &p1[offset..], &mut decoded);
            assert_eq!(decoded, codes, "len={len}");
            // Verify trailing padding bits in the final partial byte are zero.
            let rem = len % SAMPLES_PER_PLANE_BYTE;
            if rem != 0 {
                let pad_mask = !((1u8 << rem) - 1);
                assert_eq!(p0[offset + nbytes - 1] & pad_mask, 0);
                assert_eq!(p1[offset + nbytes - 1] & pad_mask, 0);
            }
        }
    }

    #[test]
    fn time_residuals_32_and_64_bit_shuffle_unshuffle() {
        let mut state = 0x55AA_33CC_1122_3344u64;
        let mut next_u64 = || {
            state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = state;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^ (z >> 31)
        };

        for wide in [false, true] {
            for len in (0..=18).chain([255, 256, 257]) {
                let residuals: Vec<u64> = (0..len)
                    .map(|i| {
                        let r = next_u64();
                        if wide && i % 5 == 0 {
                            r
                        } else {
                            r & 0xFFFF_FFFF
                        }
                    })
                    .collect();
                let nbytes = plane_byte_count(len);
                let stride = nbytes + 5;
                let offset = 3;
                let mut low = vec![0u8; 32 * stride];
                let mut high = vec![0u8; if wide { 32 * stride } else { 0 }];
                shuffle_time_residuals(
                    &residuals,
                    &mut low,
                    stride,
                    offset,
                    &mut high,
                    if wide { stride } else { 0 },
                    if wide { offset } else { 0 },
                );
                let mut out = vec![0u64; len];
                unshuffle_time_residuals(
                    &low,
                    stride,
                    offset,
                    &high,
                    if wide { stride } else { 0 },
                    if wide { Some(offset) } else { None },
                    &mut out,
                );
                assert_eq!(out, residuals, "wide={wide} len={len}");
            }
        }
    }

    #[test]
    fn bit_order_vector_and_plane_conversion_roundtrip() {
        // SPEC §8.1: u[3] = 0x0020 (zigzag(16)), u[6] = 0x0400 (zigzag(512))
        // -> bit plane 5 byte 0 = 0b0000_1000, bit plane 10 byte 0 = 0b0100_0000.
        let mut residuals = [0i16; 8];
        residuals[3] = 16;
        residuals[6] = 512;
        let cols =
            BlockColumns::new(&[0], &[8], &[0], &[0], &[0], &residuals, &[0; 8], &[]).unwrap();
        let byte_body = write_body(&cols);
        let bit_body = to_bit_planes(&byte_body, 1, 1, false);
        let planes = &bit_body[METADATA_BYTES_PER_BLOCK..METADATA_BYTES_PER_BLOCK + BIT_PLANES];
        let mut expected = [0u8; BIT_PLANES];
        expected[5] = 0b0000_1000;
        expected[10] = 0b0100_0000;
        assert_eq!(planes, &expected);
        assert_eq!(to_byte_planes(&bit_body, 1, 1, false), byte_body);
    }
}
