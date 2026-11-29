// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Garry Boyer
//! Uncompressed body serialization, `group_time_step` packing, and binary body splicing.
//!
//! Builds uncompressed byte-plane bodies from encoded value and optional time columns, applies
//! group-wide time-step GCD scaling before zstd compression, and splices updated or appended
//! blocks into an existing byte-plane body by copying untouched blocks verbatim at the byte level.

use crate::bitpacking::{pack_sample_codes, shuffle_time_residuals, write_escaped_values, zigzag};
use crate::compress::{self, ResidualLayout};
use crate::encoder::EncodedValueColumns;
use crate::format::{
    block_anchors_start, block_sizes_start, body_byte_size, compute_body_layout,
    grid_exponents_start, grid_scales_start, group_time_step, put_int64, residual_start,
    sample_code_planes_start, scale_time_columns, time_high_planes_start, time_low_planes_start,
    time_ref_quotients_start, time_starts_start, time_steps_start, BodyLayout, GroupShape,
    SeriesTable, BLOCK_FLAG_IRREGULAR_TIME, BLOCK_FLAG_SAMPLE_CODES, BYTES_PER_ANCHOR,
    BYTES_PER_ESCAPED_VALUE, BYTES_PER_EXPONENT, BYTES_PER_SCALE, BYTES_PER_SIZE,
    CODE_BYTES_PER_PLANE_BYTE, RESIDUAL_BYTES_PER_PLANE_BYTE, SAMPLES_PER_PLANE_BYTE,
    TIME_BYTES_PER_BLOCK, TIME_LOW_PLANES,
};

/// Encoded per-block and per-sample timestamp columns for a timed block group.
#[derive(Debug, Clone)]
pub struct EncodedTimeColumns {
    /// Absolute block start timestamps (`0` for empty blocks).
    pub starts: Vec<i64>,
    /// Per-block timestamp delta GCDs (`0` for empty/single-sample/constant blocks).
    pub steps: Vec<i64>,
    /// Per-block reference quotients.
    pub refs: Vec<u64>,
    /// Per-sample zigzagged time residuals (meaningful only for irregular blocks).
    pub residuals: Vec<u64>,
}

impl EncodedTimeColumns {
    /// Allocates zero-initialized time columns for `num_blocks` blocks and `num_samples` samples.
    pub fn allocate(num_blocks: usize, num_samples: usize) -> Self {
        Self {
            starts: vec![0i64; num_blocks],
            steps: vec![0i64; num_blocks],
            refs: vec![0u64; num_blocks],
            residuals: vec![0u64; num_samples],
        }
    }
}

/// Writes the low `num_bytes` little-endian bytes of `value` for `block_idx` into a byte-planed
/// metadata column starting at `field_start`.
#[inline(always)]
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

/// Copies `num_columns` consecutive columns across every row of a 2D row-major plane array.
#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn copy_2d_columns(
    dst: &mut [u8],
    dst_stride: usize,
    dst_col: usize,
    src: &[u8],
    src_stride: usize,
    src_col: usize,
    num_rows: usize,
    num_columns: usize,
) {
    if num_columns == 0 {
        return;
    }
    for row_idx in 0..num_rows {
        let d = row_idx * dst_stride + dst_col;
        let s = row_idx * src_stride + src_col;
        dst[d..d + num_columns].copy_from_slice(&src[s..s + num_columns]);
    }
}

/// Serializes value metadata columns, residual byte planes, sample-code planes, optional time
/// columns/planes, and escaped float64 values into an uncompressed byte-plane body.
pub fn write_body(
    values: &EncodedValueColumns,
    time_columns: Option<&EncodedTimeColumns>,
    layout: &BodyLayout,
) -> Result<Vec<u8>, String> {
    write_body_from_series(
        &[(values, time_columns)],
        &[0],
        time_columns.is_some(),
        layout,
    )
}

/// Serializes one or more per-series encoded columns (in `series_order`) directly into a single
/// uncompressed byte-plane body, avoiding an intermediate group-sized concatenation copy.
pub fn write_body_from_series(
    encoded: &[(&EncodedValueColumns, Option<&EncodedTimeColumns>)],
    series_order: &[usize],
    has_time: bool,
    layout: &BodyLayout,
) -> Result<Vec<u8>, String> {
    let num_blocks = layout.sample_offsets.len() - 1;
    if layout.total_time_low_bytes() != 0 && !has_time {
        return Err("irregular time blocks require time columns".to_string());
    }

    let core_size = body_byte_size(num_blocks, layout, has_time);
    let total_escaped: usize = series_order
        .iter()
        .map(|&idx| encoded[idx].0.escaped_values.len())
        .sum();
    let escaped_bytes = BYTES_PER_ESCAPED_VALUE * total_escaped;
    let mut body = vec![0u8; core_size + escaped_bytes];

    // 1. Metadata columns (flags, sizes, exponents, scales, anchors).
    let sizes_col = block_sizes_start(num_blocks);
    let exponents_col = grid_exponents_start(num_blocks);
    let scales_col = grid_scales_start(num_blocks);
    let anchors_col = block_anchors_start(num_blocks);
    let mut block_idx = 0usize;
    for &idx in series_order {
        let v = encoded[idx].0;
        for local_b in 0..v.block_flags.len() {
            body[block_idx] = v.block_flags[local_b];
            put_byte_planed(
                &mut body,
                sizes_col,
                num_blocks,
                block_idx,
                v.block_sizes[local_b],
                BYTES_PER_SIZE,
            );
            put_byte_planed(
                &mut body,
                exponents_col,
                num_blocks,
                block_idx,
                v.grid_exponents[local_b],
                BYTES_PER_EXPONENT,
            );
            put_byte_planed(
                &mut body,
                scales_col,
                num_blocks,
                block_idx,
                v.grid_scales[local_b],
                BYTES_PER_SCALE,
            );
            put_byte_planed(
                &mut body,
                anchors_col,
                num_blocks,
                block_idx,
                v.block_anchors[local_b],
                BYTES_PER_ANCHOR,
            );
            block_idx += 1;
        }
    }

    // 2. Residual byte planes (low and high byte planes).
    let total_plane_bytes = layout.total_plane_bytes();
    let res_start = residual_start(num_blocks, has_time);
    let res_len = RESIDUAL_BYTES_PER_PLANE_BYTE * total_plane_bytes;
    {
        let (low_plane, high_plane) = body[res_start..res_start + res_len]
            .split_at_mut(SAMPLES_PER_PLANE_BYTE * total_plane_bytes);
        let mut block_idx = 0usize;
        for &idx in series_order {
            let v = encoded[idx].0;
            let mut local_sample = 0usize;
            for &sz in &v.block_sizes {
                let block_len = sz as usize;
                let sample_start = SAMPLES_PER_PLANE_BYTE * layout.plane_byte_offsets[block_idx];
                for ((&res, lo), hi) in v.residuals[local_sample..local_sample + block_len]
                    .iter()
                    .zip(&mut low_plane[sample_start..sample_start + block_len])
                    .zip(&mut high_plane[sample_start..sample_start + block_len])
                {
                    let zz = zigzag(res);
                    *lo = zz as u8;
                    *hi = (zz >> 8) as u8;
                }
                local_sample += block_len;
                block_idx += 1;
            }
        }
    }

    // 3. Sample-code planes.
    let total_code_bytes = layout.total_code_plane_bytes();
    let code_start = sample_code_planes_start(num_blocks, total_plane_bytes, has_time);
    if total_code_bytes > 0 {
        let (plane0, plane1) = body
            [code_start..code_start + CODE_BYTES_PER_PLANE_BYTE * total_code_bytes]
            .split_at_mut(total_code_bytes);
        let mut block_idx = 0usize;
        for &idx in series_order {
            let v = encoded[idx].0;
            let mut local_sample = 0usize;
            for (&flags, &sz) in v.block_flags.iter().zip(v.block_sizes.iter()) {
                let block_len = sz as usize;
                if (flags & BLOCK_FLAG_SAMPLE_CODES) != 0 {
                    pack_sample_codes(
                        &v.sample_codes[local_sample..local_sample + block_len],
                        plane0,
                        plane1,
                        layout.code_plane_offsets[block_idx],
                    );
                }
                local_sample += block_len;
                block_idx += 1;
            }
        }
    }

    // 4. Optional time columns and time residual planes (restarting chain at each series).
    if has_time {
        let starts_col = time_starts_start(num_blocks);
        let steps_col = time_steps_start(num_blocks);
        let refs_col = time_ref_quotients_start(num_blocks);
        let mut block_idx = 0usize;
        for &idx in series_order {
            let (v, tc_opt) = encoded[idx];
            let tc = tc_opt.expect("timed series requires time columns");
            let mut previous_start = 0i64;
            let mut seen_nonempty = false;
            for local_b in 0..v.block_sizes.len() {
                if layout.restarts_chain(block_idx) {
                    seen_nonempty = false;
                }
                if v.block_sizes[local_b] != 0 {
                    let stored_start = if seen_nonempty {
                        (tc.starts[local_b] as u64).wrapping_sub(previous_start as u64) as i64
                    } else {
                        tc.starts[local_b]
                    };
                    previous_start = tc.starts[local_b];
                    seen_nonempty = true;
                    put_int64(&mut body, starts_col, num_blocks, block_idx, stored_start);
                    put_int64(
                        &mut body,
                        steps_col,
                        num_blocks,
                        block_idx,
                        tc.steps[local_b],
                    );
                    put_int64(
                        &mut body,
                        refs_col,
                        num_blocks,
                        block_idx,
                        tc.refs[local_b] as i64,
                    );
                }
                block_idx += 1;
            }
        }

        let total_tlow = layout.total_time_low_bytes();
        let total_thigh = layout.total_time_high_bytes();
        if total_tlow > 0 {
            let low_start = time_low_planes_start(num_blocks, total_plane_bytes, total_code_bytes);
            let low_len = TIME_LOW_PLANES * total_tlow;
            let high_len = TIME_LOW_PLANES * total_thigh;
            let (time_low_planes, time_high_planes) =
                body[low_start..low_start + low_len + high_len].split_at_mut(low_len);
            let mut block_idx = 0usize;
            for &idx in series_order {
                let (v, tc_opt) = encoded[idx];
                let tc = tc_opt.expect("timed series requires time columns");
                let mut local_sample = 0usize;
                for (&flags, &sz) in v.block_flags.iter().zip(v.block_sizes.iter()) {
                    let block_len = sz as usize;
                    if (flags & BLOCK_FLAG_IRREGULAR_TIME) != 0 {
                        shuffle_time_residuals(
                            &tc.residuals[local_sample..local_sample + block_len],
                            time_low_planes,
                            total_tlow,
                            layout.time_low_offsets[block_idx],
                            time_high_planes,
                            total_thigh,
                            layout.time_high_offsets[block_idx],
                        );
                    }
                    local_sample += block_len;
                    block_idx += 1;
                }
            }
        }
    }

    // 5. Escaped float64 values trailer (byte-planed across all series together).
    if total_escaped > 0 {
        if series_order.len() == 1 {
            write_escaped_values(
                &encoded[series_order[0]].0.escaped_values,
                &mut body[core_size..],
            );
        } else {
            let mut all_escaped = Vec::with_capacity(total_escaped);
            for &idx in series_order {
                all_escaped.extend_from_slice(&encoded[idx].0.escaped_values);
            }
            write_escaped_values(&all_escaped, &mut body[core_size..]);
        }
    }

    Ok(body)
}

/// Factors out any common `group_time_step` (> 1) from a byte-plane body and compresses it into a
/// complete block group (header + zstd frame).
#[allow(clippy::too_many_arguments)]
pub fn pack_body(
    mut body: Vec<u8>,
    layout: &BodyLayout,
    num_blocks: usize,
    num_samples: usize,
    time_unit: u8,
    residual_layout: ResidualLayout,
    flush: bool,
    zstd_levels: &[i32],
    series: Option<&SeriesTable>,
) -> Result<Vec<u8>, String> {
    let has_time = time_unit != 0;
    let mut has_group_time_step = false;
    if has_time {
        let step = group_time_step(&body, layout);
        if step > 1 {
            scale_time_columns(&mut body, layout, step, true);
            body.extend_from_slice(&step.to_le_bytes());
            has_group_time_step = true;
        }
    }
    let shape = GroupShape {
        num_blocks,
        num_samples,
        num_plane_bytes: layout.total_plane_bytes(),
        time_unit,
        group_time_step: has_group_time_step,
        num_series: series.map_or(0, |t| t.tags.len()),
        series_table: series.map_or_else(Vec::new, SeriesTable::to_bytes),
        series_plane_starts: series.map_or_else(Vec::new, |t| {
            let mut block = 0;
            t.block_counts[..t.block_counts.len().saturating_sub(1)]
                .iter()
                .map(|&c| {
                    block += c;
                    layout.plane_byte_offsets[block]
                })
                .collect()
        }),
    };
    if !shape.fits_header() {
        return Err("block group shape doesn't fit the header".to_string());
    }
    compress::pack(&shape, &body, residual_layout, flush, zstd_levels)
}

/// Builds a new uncompressed byte-plane body (excluding the escaped-values trailer) by copying
/// carried-over blocks verbatim from `old_body` and packing newly encoded blocks from
/// `new_values` / `new_time`.
///
/// Precondition: `old_body` uses byte-planed residuals. `new_block_ids` is strictly increasing and
/// covers every index `>= old_num_blocks`.
#[allow(clippy::too_many_arguments)]
pub fn splice_body(
    old_body: &[u8],
    old_layout: &BodyLayout,
    old_time_starts: Option<&[i64]>,
    new_block_ids: &[usize],
    new_values: &EncodedValueColumns,
    new_time: Option<&EncodedTimeColumns>,
    new_sample_offsets: &[usize],
) -> Result<(Vec<u8>, BodyLayout), String> {
    let old_num_blocks = old_layout.sample_offsets.len() - 1;
    let num_blocks = if let Some(&last_new) = new_block_ids.last() {
        old_num_blocks.max(last_new + 1)
    } else {
        old_num_blocks
    };
    let has_time = old_time_starts.is_some();

    let mut new_ranks = vec![None; num_blocks];
    for (rank, &block_idx) in new_block_ids.iter().enumerate() {
        new_ranks[block_idx] = Some(rank);
    }
    if new_ranks[old_num_blocks..].iter().any(|r| r.is_none()) {
        return Err("every block past the old block group's end must be new".to_string());
    }

    let mut block_flags = vec![0u8; num_blocks];
    block_flags[..old_num_blocks].copy_from_slice(&old_body[..old_num_blocks]);
    for (rank, &block_idx) in new_block_ids.iter().enumerate() {
        block_flags[block_idx] = new_values.block_flags[rank];
    }

    let mut block_sizes = vec![0i64; num_blocks];
    for (block_idx, dst) in block_sizes.iter_mut().enumerate().take(old_num_blocks) {
        *dst = (old_layout.sample_offsets[block_idx + 1] - old_layout.sample_offsets[block_idx])
            as i64;
    }
    for (rank, &block_idx) in new_block_ids.iter().enumerate() {
        block_sizes[block_idx] = new_values.block_sizes[rank];
    }

    let layout = compute_body_layout(&block_flags, &block_sizes);
    let mut out_body = vec![0u8; body_byte_size(num_blocks, &layout, has_time)];

    let old_plane_bytes = old_layout.total_plane_bytes();
    let num_plane_bytes = layout.total_plane_bytes();
    let old_code_bytes = old_layout.total_code_plane_bytes();
    let num_code_bytes = layout.total_code_plane_bytes();
    let old_tlow_bytes = old_layout.total_time_low_bytes();
    let num_tlow_bytes = layout.total_time_low_bytes();
    let old_thigh_bytes = old_layout.total_time_high_bytes();
    let num_thigh_bytes = layout.total_time_high_bytes();

    let old_res_start = residual_start(old_num_blocks, has_time);
    let new_res_start = residual_start(num_blocks, has_time);
    let old_code_start = sample_code_planes_start(old_num_blocks, old_plane_bytes, has_time);
    let new_code_start = sample_code_planes_start(num_blocks, num_plane_bytes, has_time);
    let old_tlow_start = if has_time {
        time_low_planes_start(old_num_blocks, old_plane_bytes, old_code_bytes)
    } else {
        0
    };
    let new_tlow_start = if has_time {
        time_low_planes_start(num_blocks, num_plane_bytes, num_code_bytes)
    } else {
        0
    };
    let old_thigh_start = if has_time {
        time_high_planes_start(
            old_num_blocks,
            old_plane_bytes,
            old_code_bytes,
            old_tlow_bytes,
        )
    } else {
        0
    };
    let new_thigh_start = if has_time {
        time_high_planes_start(num_blocks, num_plane_bytes, num_code_bytes, num_tlow_bytes)
    } else {
        0
    };

    let mut column_fields = vec![
        (0usize, 0usize, 1usize),
        (
            block_sizes_start(num_blocks),
            block_sizes_start(old_num_blocks),
            BYTES_PER_SIZE,
        ),
        (
            grid_exponents_start(num_blocks),
            grid_exponents_start(old_num_blocks),
            BYTES_PER_EXPONENT,
        ),
        (
            grid_scales_start(num_blocks),
            grid_scales_start(old_num_blocks),
            BYTES_PER_SCALE,
        ),
        (
            block_anchors_start(num_blocks),
            block_anchors_start(old_num_blocks),
            BYTES_PER_ANCHOR,
        ),
    ];
    if has_time {
        column_fields.push((
            time_starts_start(num_blocks),
            time_starts_start(old_num_blocks),
            TIME_BYTES_PER_BLOCK,
        ));
    }

    let sizes_col = block_sizes_start(num_blocks);
    let exponents_col = grid_exponents_start(num_blocks);
    let scales_col = grid_scales_start(num_blocks);
    let anchors_col = block_anchors_start(num_blocks);
    let starts_col = time_starts_start(num_blocks);
    let steps_col = time_steps_start(num_blocks);
    let refs_col = time_ref_quotients_start(num_blocks);

    let mut previous_start = 0i64;
    let mut seen_nonempty = false;
    let mut block_idx = 0usize;

    while block_idx < num_blocks {
        let Some(rank) = new_ranks[block_idx] else {
            // Coalesce contiguous runs of carried-over blocks for bulk copying.
            let mut run_end = block_idx + 1;
            while run_end < num_blocks && new_ranks[run_end].is_none() {
                run_end += 1;
            }
            let run_len = run_end - block_idx;
            for &(new_field, old_field, num_planes) in &column_fields {
                for plane_idx in 0..num_planes {
                    let dst_off = new_field + plane_idx * num_blocks + block_idx;
                    let src_off = old_field + plane_idx * old_num_blocks + block_idx;
                    out_body[dst_off..dst_off + run_len]
                        .copy_from_slice(&old_body[src_off..src_off + run_len]);
                }
            }
            if let Some(old_starts) = old_time_starts {
                // Re-anchor only the first non-empty block in the run against the preceding
                // block's start.
                let mut last_nonempty: Option<usize> = None;
                for run_idx in block_idx..run_end {
                    if block_sizes[run_idx] != 0 {
                        if last_nonempty.is_none() {
                            let start = old_starts[run_idx];
                            let stored = if seen_nonempty {
                                (start as u64).wrapping_sub(previous_start as u64) as i64
                            } else {
                                start
                            };
                            put_int64(&mut out_body, starts_col, num_blocks, run_idx, stored);
                        }
                        last_nonempty = Some(run_idx);
                    }
                }
                if let Some(last_idx) = last_nonempty {
                    previous_start = old_starts[last_idx];
                    seen_nonempty = true;
                }
            }
            // Bulk-copy residual, code, and time-residual planes for [block_idx, run_end).
            let run_plane_bytes =
                layout.plane_byte_offsets[run_end] - layout.plane_byte_offsets[block_idx];
            copy_2d_columns(
                &mut out_body[new_res_start
                    ..new_res_start + RESIDUAL_BYTES_PER_PLANE_BYTE * num_plane_bytes],
                SAMPLES_PER_PLANE_BYTE * num_plane_bytes,
                SAMPLES_PER_PLANE_BYTE * layout.plane_byte_offsets[block_idx],
                &old_body[old_res_start
                    ..old_res_start + RESIDUAL_BYTES_PER_PLANE_BYTE * old_plane_bytes],
                SAMPLES_PER_PLANE_BYTE * old_plane_bytes,
                SAMPLES_PER_PLANE_BYTE * old_layout.plane_byte_offsets[block_idx],
                2,
                SAMPLES_PER_PLANE_BYTE * run_plane_bytes,
            );
            copy_2d_columns(
                &mut out_body
                    [new_code_start..new_code_start + CODE_BYTES_PER_PLANE_BYTE * num_code_bytes],
                num_code_bytes,
                layout.code_plane_offsets[block_idx],
                &old_body
                    [old_code_start..old_code_start + CODE_BYTES_PER_PLANE_BYTE * old_code_bytes],
                old_code_bytes,
                old_layout.code_plane_offsets[block_idx],
                2,
                layout.code_plane_offsets[run_end] - layout.code_plane_offsets[block_idx],
            );
            if has_time {
                copy_2d_columns(
                    &mut out_body
                        [new_tlow_start..new_tlow_start + TIME_LOW_PLANES * num_tlow_bytes],
                    num_tlow_bytes,
                    layout.time_low_offsets[block_idx],
                    &old_body[old_tlow_start..old_tlow_start + TIME_LOW_PLANES * old_tlow_bytes],
                    old_tlow_bytes,
                    old_layout.time_low_offsets[block_idx],
                    TIME_LOW_PLANES,
                    layout.time_low_offsets[run_end] - layout.time_low_offsets[block_idx],
                );
                copy_2d_columns(
                    &mut out_body
                        [new_thigh_start..new_thigh_start + TIME_LOW_PLANES * num_thigh_bytes],
                    num_thigh_bytes,
                    layout.time_high_offsets[block_idx],
                    &old_body[old_thigh_start..old_thigh_start + TIME_LOW_PLANES * old_thigh_bytes],
                    old_thigh_bytes,
                    old_layout.time_high_offsets[block_idx],
                    TIME_LOW_PLANES,
                    layout.time_high_offsets[run_end] - layout.time_high_offsets[block_idx],
                );
            }
            block_idx = run_end;
            continue;
        };

        // Pack a single replaced or appended block from `new_values` / `new_time`.
        let block_len = block_sizes[block_idx] as usize;
        let flags = block_flags[block_idx];
        out_body[block_idx] = flags;
        put_byte_planed(
            &mut out_body,
            sizes_col,
            num_blocks,
            block_idx,
            block_sizes[block_idx],
            BYTES_PER_SIZE,
        );
        put_byte_planed(
            &mut out_body,
            exponents_col,
            num_blocks,
            block_idx,
            new_values.grid_exponents[rank],
            BYTES_PER_EXPONENT,
        );
        put_byte_planed(
            &mut out_body,
            scales_col,
            num_blocks,
            block_idx,
            new_values.grid_scales[rank],
            BYTES_PER_SCALE,
        );
        put_byte_planed(
            &mut out_body,
            anchors_col,
            num_blocks,
            block_idx,
            new_values.block_anchors[rank],
            BYTES_PER_ANCHOR,
        );

        if has_time {
            let mut stored_start = 0i64;
            let mut time_step = 0i64;
            let mut time_ref = 0i64;
            if block_len != 0 {
                let tc = new_time.expect("timed splice requires new_time");
                let start = tc.starts[rank];
                time_step = tc.steps[rank];
                time_ref = tc.refs[rank] as i64;
                stored_start = if seen_nonempty {
                    (start as u64).wrapping_sub(previous_start as u64) as i64
                } else {
                    start
                };
                previous_start = start;
                seen_nonempty = true;
            }
            put_int64(
                &mut out_body,
                starts_col,
                num_blocks,
                block_idx,
                stored_start,
            );
            put_int64(&mut out_body, steps_col, num_blocks, block_idx, time_step);
            put_int64(&mut out_body, refs_col, num_blocks, block_idx, time_ref);
        }

        if block_len != 0 {
            let first_sample = new_sample_offsets[rank];
            let end_sample = first_sample + block_len;
            let sample_start = SAMPLES_PER_PLANE_BYTE * layout.plane_byte_offsets[block_idx];
            {
                let (low_plane, high_plane) = out_body[new_res_start
                    ..new_res_start + RESIDUAL_BYTES_PER_PLANE_BYTE * num_plane_bytes]
                    .split_at_mut(SAMPLES_PER_PLANE_BYTE * num_plane_bytes);
                for ((&res, lo), hi) in new_values.residuals[first_sample..end_sample]
                    .iter()
                    .zip(&mut low_plane[sample_start..sample_start + block_len])
                    .zip(&mut high_plane[sample_start..sample_start + block_len])
                {
                    let zz = zigzag(res);
                    *lo = zz as u8;
                    *hi = (zz >> 8) as u8;
                }
            }
            if (flags & BLOCK_FLAG_SAMPLE_CODES) != 0 {
                let (plane0, plane1) = out_body
                    [new_code_start..new_code_start + CODE_BYTES_PER_PLANE_BYTE * num_code_bytes]
                    .split_at_mut(num_code_bytes);
                pack_sample_codes(
                    &new_values.sample_codes[first_sample..end_sample],
                    plane0,
                    plane1,
                    layout.code_plane_offsets[block_idx],
                );
            }
            if has_time && (flags & BLOCK_FLAG_IRREGULAR_TIME) != 0 {
                let tc = new_time.expect("timed splice requires new_time");
                let low_len = TIME_LOW_PLANES * num_tlow_bytes;
                let high_len = TIME_LOW_PLANES * num_thigh_bytes;
                let (time_low_planes, time_high_planes) = out_body
                    [new_tlow_start..new_tlow_start + low_len + high_len]
                    .split_at_mut(low_len);
                shuffle_time_residuals(
                    &tc.residuals[first_sample..end_sample],
                    time_low_planes,
                    num_tlow_bytes,
                    layout.time_low_offsets[block_idx],
                    time_high_planes,
                    num_thigh_bytes,
                    layout.time_high_offsets[block_idx],
                );
            }
        }
        block_idx += 1;
    }

    Ok((out_body, layout))
}

/// One contiguous range of blocks `[start_block, end_block)` to copy verbatim from a normalized
/// byte-plane body into a new body.
pub struct BlockSlice<'a> {
    /// Normalized byte-plane body (with `group_time_step` already unscaled).
    pub body: &'a [u8],
    /// Layout of `body`.
    pub layout: &'a BodyLayout,
    /// Per-block flags of `body`.
    pub block_flags: &'a [u8],
    /// Per-block sample counts of `body`.
    pub block_sizes: &'a [i64],
    /// Absolute per-block start timestamps of `body` (`None` when untimed).
    pub time_starts: Option<&'a [i64]>,
    /// Escaped float64 values trailer of `body`.
    pub escaped_values: &'a [f64],
    /// Cumulative escape offsets per block (`len == num_blocks + 1`).
    pub escape_offsets: &'a [usize],
    /// First block index to copy (inclusive).
    pub start_block: usize,
    /// Last block index to copy (exclusive).
    pub end_block: usize,
}

/// Copies contiguous block ranges from one or more normalized byte-plane bodies verbatim into a
/// single new byte-plane body (including escaped values), re-anchoring `time_starts` across slice
/// boundaries without decoding or re-quantizing any samples.
///
/// Precondition: each `BlockSlice` must belong to a single series (no internal `time_starts` chain
/// restarts within `[start_block, end_block)`).
pub fn copy_block_ranges(slices: &[BlockSlice<'_>], has_time: bool) -> (Vec<u8>, BodyLayout) {
    let num_blocks: usize = slices.iter().map(|s| s.end_block - s.start_block).sum();
    let mut out_flags = Vec::with_capacity(num_blocks);
    let mut out_sizes = Vec::with_capacity(num_blocks);
    let mut total_escaped = 0usize;
    for sl in slices {
        out_flags.extend_from_slice(&sl.block_flags[sl.start_block..sl.end_block]);
        out_sizes.extend_from_slice(&sl.block_sizes[sl.start_block..sl.end_block]);
        total_escaped += sl.escape_offsets[sl.end_block] - sl.escape_offsets[sl.start_block];
    }

    let out_layout = compute_body_layout(&out_flags, &out_sizes);
    let core_size = body_byte_size(num_blocks, &out_layout, has_time);
    let escaped_bytes = BYTES_PER_ESCAPED_VALUE * total_escaped;
    let mut out_body = vec![0u8; core_size + escaped_bytes];

    let dst_plane_bytes = out_layout.total_plane_bytes();
    let dst_code_bytes = out_layout.total_code_plane_bytes();
    let dst_tlow_bytes = out_layout.total_time_low_bytes();
    let dst_thigh_bytes = out_layout.total_time_high_bytes();

    let dst_res_start = residual_start(num_blocks, has_time);
    let dst_code_start = sample_code_planes_start(num_blocks, dst_plane_bytes, has_time);
    let dst_tlow_start = if has_time {
        time_low_planes_start(num_blocks, dst_plane_bytes, dst_code_bytes)
    } else {
        0
    };
    let dst_thigh_start = if has_time {
        time_high_planes_start(num_blocks, dst_plane_bytes, dst_code_bytes, dst_tlow_bytes)
    } else {
        0
    };
    let dst_starts_col = time_starts_start(num_blocks);

    let mut dst_block = 0usize;
    let mut previous_start = 0i64;
    let mut seen_nonempty = false;
    let mut out_escaped = Vec::with_capacity(total_escaped);

    for sl in slices {
        let run_len = sl.end_block - sl.start_block;
        if run_len == 0 {
            continue;
        }
        let src_num_blocks = sl.block_sizes.len();
        let src_plane_bytes = sl.layout.total_plane_bytes();
        let src_code_bytes = sl.layout.total_code_plane_bytes();
        let src_tlow_bytes = sl.layout.total_time_low_bytes();
        let src_thigh_bytes = sl.layout.total_time_high_bytes();

        // 1. Metadata columns.
        let fields = [
            (0usize, 0usize, 1usize),
            (
                block_sizes_start(num_blocks),
                block_sizes_start(src_num_blocks),
                BYTES_PER_SIZE,
            ),
            (
                grid_exponents_start(num_blocks),
                grid_exponents_start(src_num_blocks),
                BYTES_PER_EXPONENT,
            ),
            (
                grid_scales_start(num_blocks),
                grid_scales_start(src_num_blocks),
                BYTES_PER_SCALE,
            ),
            (
                block_anchors_start(num_blocks),
                block_anchors_start(src_num_blocks),
                BYTES_PER_ANCHOR,
            ),
            (
                if has_time {
                    time_starts_start(num_blocks)
                } else {
                    0
                },
                if has_time {
                    time_starts_start(src_num_blocks)
                } else {
                    0
                },
                if has_time { TIME_BYTES_PER_BLOCK } else { 0 },
            ),
        ];
        let n_fields = if has_time { 6 } else { 5 };
        for &(dst_field, src_field, num_planes) in &fields[..n_fields] {
            for plane_idx in 0..num_planes {
                let d = dst_field + plane_idx * num_blocks + dst_block;
                let s = src_field + plane_idx * src_num_blocks + sl.start_block;
                out_body[d..d + run_len].copy_from_slice(&sl.body[s..s + run_len]);
            }
        }

        // Re-anchor the first non-empty block of this slice in the output time_starts chain.
        if let Some(src_starts) = sl.time_starts {
            let mut last_nonempty: Option<usize> = None;
            for offset in 0..run_len {
                let src_b = sl.start_block + offset;
                debug_assert!(offset == 0 || !sl.layout.restarts_chain(src_b));
                if sl.block_sizes[src_b] != 0 {
                    if last_nonempty.is_none() {
                        let start = src_starts[src_b];
                        let stored = if seen_nonempty {
                            (start as u64).wrapping_sub(previous_start as u64) as i64
                        } else {
                            start
                        };
                        put_int64(
                            &mut out_body,
                            dst_starts_col,
                            num_blocks,
                            dst_block + offset,
                            stored,
                        );
                    }
                    last_nonempty = Some(src_b);
                }
            }
            if let Some(last_b) = last_nonempty {
                previous_start = src_starts[last_b];
                seen_nonempty = true;
            }
        }

        // 2. Per-sample residual, sample-code, and time-residual planes.
        let src_res_start = residual_start(src_num_blocks, has_time);
        let run_plane_bytes = sl.layout.plane_byte_offsets[sl.end_block]
            - sl.layout.plane_byte_offsets[sl.start_block];
        copy_2d_columns(
            &mut out_body
                [dst_res_start..dst_res_start + RESIDUAL_BYTES_PER_PLANE_BYTE * dst_plane_bytes],
            SAMPLES_PER_PLANE_BYTE * dst_plane_bytes,
            SAMPLES_PER_PLANE_BYTE * out_layout.plane_byte_offsets[dst_block],
            &sl.body
                [src_res_start..src_res_start + RESIDUAL_BYTES_PER_PLANE_BYTE * src_plane_bytes],
            SAMPLES_PER_PLANE_BYTE * src_plane_bytes,
            SAMPLES_PER_PLANE_BYTE * sl.layout.plane_byte_offsets[sl.start_block],
            2,
            SAMPLES_PER_PLANE_BYTE * run_plane_bytes,
        );

        let src_code_start = sample_code_planes_start(src_num_blocks, src_plane_bytes, has_time);
        copy_2d_columns(
            &mut out_body
                [dst_code_start..dst_code_start + CODE_BYTES_PER_PLANE_BYTE * dst_code_bytes],
            dst_code_bytes,
            out_layout.code_plane_offsets[dst_block],
            &sl.body[src_code_start..src_code_start + CODE_BYTES_PER_PLANE_BYTE * src_code_bytes],
            src_code_bytes,
            sl.layout.code_plane_offsets[sl.start_block],
            2,
            sl.layout.code_plane_offsets[sl.end_block]
                - sl.layout.code_plane_offsets[sl.start_block],
        );

        if has_time {
            let src_tlow_start =
                time_low_planes_start(src_num_blocks, src_plane_bytes, src_code_bytes);
            let src_thigh_start = time_high_planes_start(
                src_num_blocks,
                src_plane_bytes,
                src_code_bytes,
                src_tlow_bytes,
            );
            copy_2d_columns(
                &mut out_body[dst_tlow_start..dst_tlow_start + TIME_LOW_PLANES * dst_tlow_bytes],
                dst_tlow_bytes,
                out_layout.time_low_offsets[dst_block],
                &sl.body[src_tlow_start..src_tlow_start + TIME_LOW_PLANES * src_tlow_bytes],
                src_tlow_bytes,
                sl.layout.time_low_offsets[sl.start_block],
                TIME_LOW_PLANES,
                sl.layout.time_low_offsets[sl.end_block]
                    - sl.layout.time_low_offsets[sl.start_block],
            );
            copy_2d_columns(
                &mut out_body[dst_thigh_start..dst_thigh_start + TIME_LOW_PLANES * dst_thigh_bytes],
                dst_thigh_bytes,
                out_layout.time_high_offsets[dst_block],
                &sl.body[src_thigh_start..src_thigh_start + TIME_LOW_PLANES * src_thigh_bytes],
                src_thigh_bytes,
                sl.layout.time_high_offsets[sl.start_block],
                TIME_LOW_PLANES,
                sl.layout.time_high_offsets[sl.end_block]
                    - sl.layout.time_high_offsets[sl.start_block],
            );
        }

        // 3. Escaped float64 values.
        let esc0 = sl.escape_offsets[sl.start_block];
        let esc1 = sl.escape_offsets[sl.end_block];
        out_escaped.extend_from_slice(&sl.escaped_values[esc0..esc1]);

        dst_block += run_len;
    }

    if !out_escaped.is_empty() {
        write_escaped_values(&out_escaped, &mut out_body[core_size..]);
    }

    (out_body, out_layout)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::encoder::{encode_value_columns, EncodeParams};
    use crate::grids::{GRIDS_RATIONAL, NO_FLOOR_EXP};
    use crate::group::{encode_time_columns, sample_offsets};

    fn test_params() -> EncodeParams {
        EncodeParams {
            min_bits: 1,
            max_bits: 16,
            orders_mask: 0b1111,
            noise_factor: 0.0,
            target_bits: 0.0,
            grids: GRIDS_RATIONAL,
            tolerance_exp: NO_FLOOR_EXP,
            tol_step: 0.0,
        }
    }

    #[test]
    fn splice_body_copies_carried_blocks_verbatim_without_unpacking() {
        let params = test_params();
        let old_sizes = [12i64, 9, 0, 17];
        let old_total: usize = old_sizes.iter().map(|&s| s as usize).sum();
        let old_samples: Vec<f64> = (0..old_total)
            .map(|i| {
                if i == 3 {
                    f64::NAN
                } else {
                    (i as f64) * 0.25 + (i as f64 * 0.1).sin()
                }
            })
            .collect();
        let old_ticks: Vec<i64> = (0..old_total)
            .map(|i| 10_000 + (i as i64) * 100 + ((i as i64 * 7) % 13))
            .collect();
        let old_offsets = sample_offsets(&old_sizes);
        let mut old_val =
            encode_value_columns(&old_samples, &old_sizes, &[], &[], &params).unwrap();
        let old_time =
            encode_time_columns(&old_ticks, &old_offsets, &mut old_val.block_flags).unwrap();
        let old_layout = compute_body_layout(&old_val.block_flags, &old_sizes);
        let mut old_body = write_body(&old_val, Some(&old_time), &old_layout).unwrap();

        // Stamp a recognizable sentinel pattern into block 0's and block 3's residual bytes in
        // `old_body`. Because `splice_body` copies carried blocks verbatim without unpacking, the
        // exact sentinel bytes must survive into `spliced_body` at the new offsets.
        let old_res_start = residual_start(old_sizes.len(), true);
        let old_plane_bytes = old_layout.total_plane_bytes();
        let b0_lo_start = old_res_start + SAMPLES_PER_PLANE_BYTE * old_layout.plane_byte_offsets[0];
        let b0_hi_start = b0_lo_start + SAMPLES_PER_PLANE_BYTE * old_plane_bytes;
        let b3_lo_start = old_res_start + SAMPLES_PER_PLANE_BYTE * old_layout.plane_byte_offsets[3];
        let b3_hi_start = b3_lo_start + SAMPLES_PER_PLANE_BYTE * old_plane_bytes;
        let b0_len = SAMPLES_PER_PLANE_BYTE
            * (old_layout.plane_byte_offsets[1] - old_layout.plane_byte_offsets[0]);
        let b3_len = SAMPLES_PER_PLANE_BYTE
            * (old_layout.plane_byte_offsets[4] - old_layout.plane_byte_offsets[3]);
        for (idx, b) in old_body[b0_lo_start..b0_lo_start + b0_len]
            .iter_mut()
            .enumerate()
        {
            *b = 0xA0u8.wrapping_add(idx as u8);
        }
        for (idx, b) in old_body[b3_hi_start..b3_hi_start + b3_len]
            .iter_mut()
            .enumerate()
        {
            *b = 0x50u8.wrapping_add(idx as u8);
        }
        let saved_b0_lo = old_body[b0_lo_start..b0_lo_start + b0_len].to_vec();
        let saved_b0_hi = old_body[b0_hi_start..b0_hi_start + b0_len].to_vec();
        let saved_b3_lo = old_body[b3_lo_start..b3_lo_start + b3_len].to_vec();
        let saved_b3_hi = old_body[b3_hi_start..b3_hi_start + b3_len].to_vec();

        // Replace block 1 (changing its size from 9 to 21) and append block 4 (size 5).
        let new_ids = [1usize, 4];
        let new_sizes = [21i64, 5];
        let new_samples: Vec<f64> = (0..26).map(|i| -50.0 + (i as f64) * 1.5).collect();
        let new_ticks: Vec<i64> = (0..21)
            .map(|i| 11_200 + i * 30)
            .chain((0..5).map(|i| 20_000 + i * 50))
            .collect();
        let new_offsets = sample_offsets(&new_sizes);
        let mut new_val =
            encode_value_columns(&new_samples, &new_sizes, &[], &[], &params).unwrap();
        let new_time =
            encode_time_columns(&new_ticks, &new_offsets, &mut new_val.block_flags).unwrap();

        let (spliced_body, new_layout) = splice_body(
            &old_body,
            &old_layout,
            Some(&old_time.starts),
            &new_ids,
            &new_val,
            Some(&new_time),
            &new_offsets,
        )
        .unwrap();

        let new_res_start = residual_start(5, true);
        let new_plane_bytes = new_layout.total_plane_bytes();
        let nb0_lo = new_res_start + SAMPLES_PER_PLANE_BYTE * new_layout.plane_byte_offsets[0];
        let nb0_hi = nb0_lo + SAMPLES_PER_PLANE_BYTE * new_plane_bytes;
        let nb3_lo = new_res_start + SAMPLES_PER_PLANE_BYTE * new_layout.plane_byte_offsets[3];
        let nb3_hi = nb3_lo + SAMPLES_PER_PLANE_BYTE * new_plane_bytes;

        assert_eq!(
            &spliced_body[nb0_lo..nb0_lo + b0_len],
            saved_b0_lo.as_slice()
        );
        assert_eq!(
            &spliced_body[nb0_hi..nb0_hi + b0_len],
            saved_b0_hi.as_slice()
        );
        assert_eq!(
            &spliced_body[nb3_lo..nb3_lo + b3_len],
            saved_b3_lo.as_slice()
        );
        assert_eq!(
            &spliced_body[nb3_hi..nb3_hi + b3_len],
            saved_b3_hi.as_slice()
        );

        // Also reject missing gap blocks past old_num_blocks.
        let err = splice_body(
            &old_body,
            &old_layout,
            Some(&old_time.starts),
            &[1, 5],
            &new_val,
            Some(&new_time),
            &new_offsets,
        );
        assert!(err.is_err());
    }
}
