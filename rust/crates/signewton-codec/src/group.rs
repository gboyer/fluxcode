// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Garry Boyer
//! Block-group orchestration: unified untimed/timed encoding and binary splicing updates.
//!
//! Mirrors `signewton/codec/_group.py` with 100% behavioral and bit-for-bit parity. Handles:
//! - Unified encoding of untimed and timed block groups (including optional `time_error`
//!   rounding and `group_time_step` scaling).
//! - Binary splicing of replacement/appended blocks into an existing compressed block group
//!   while copying untouched blocks verbatim at the byte level.

use crate::bitpacking::{to_byte_planes, to_byte_planes_mixed, write_escaped_values, zigzag};
use crate::body::{
    copy_block_ranges, pack_body, splice_body, write_body, write_body_from_series, BlockSlice,
    EncodedTimeColumns,
};
use crate::compress::ResidualLayout;
use crate::decoder::{decode_blocks, decompress_body, DecodeError, ParsedGroup};
use crate::encoder::{
    encode_untimed_group, encode_value_columns_holding, BlockPrior, EncodeParams,
    EncodedValueColumns, Priors, SampleOrigin,
};
use crate::escapes::{splice_escaped_values, stored_escaped_samples};
use crate::format::{
    check_tag, compute_body_layout, get_int16, get_uint32, grid_exponents_start, grid_scales_start,
    BodyLayout, SeriesTable, BLOCK_FLAG_DECIMAL, BLOCK_FLAG_IRREGULAR_TIME, BLOCK_FLAG_SCALED,
    BYTES_PER_ESCAPED_VALUE, MAX_BLOCKS, MAX_BLOCK_LEN, MAX_GROUP_SAMPLES, MAX_SERIES,
    MAX_VALID_TIME_UNIT,
};
use crate::time::{
    encode_times, expand_times, read_time_columns, read_time_residuals, TimeEncodeError, INT64_MIN,
};
use crate::time_rounding::{decrease_error_message, snap_ticks, TIME_ERROR_SLACK};

/// Result of encoding a block group (untimed or timed).
#[derive(Debug, Clone)]
pub struct EncodedGroup {
    /// Complete compressed block group bytes (8-byte header + zstd frame, or 10-byte header when
    /// tagged).
    pub payload: Vec<u8>,
    /// Per-block minimum finite sample (`NaN` if empty or all non-finite).
    pub block_min: Vec<f64>,
    /// Per-block maximum finite sample (`NaN` if empty or all non-finite).
    pub block_max: Vec<f64>,
    /// Per-block mean finite sample (`NaN` if empty or all non-finite).
    pub block_mean: Vec<f64>,
    /// Per-block start timestamp ticks (`INT64_MIN` for empty blocks), or `None` when untimed.
    pub block_start_times: Option<Vec<i64>>,
    /// Stored series tags in group order, or `None` for an untagged group.
    pub tags: Option<Vec<String>>,
    /// Block counts per stored series, or `None` for an untagged group.
    pub series_block_counts: Option<Vec<usize>>,
}

/// Result of updating (splicing) blocks in an existing block group.
#[derive(Debug, Clone)]
pub struct UpdatedGroup {
    /// Complete updated compressed block group bytes (8-byte header + zstd frame).
    pub payload: Vec<u8>,
    /// Strictly increasing indices of all replaced/appended blocks (including empty gap blocks).
    pub indices: Vec<i64>,
    /// Per-updated-block minimum finite sample (`NaN` if empty or all non-finite).
    pub block_min: Vec<f64>,
    /// Per-updated-block maximum finite sample (`NaN` if empty or all non-finite).
    pub block_max: Vec<f64>,
    /// Per-updated-block mean finite sample (`NaN` if empty or all non-finite).
    pub block_mean: Vec<f64>,
    /// Per-updated-block start timestamp ticks (`INT64_MIN` for empty blocks), or `None` when
    /// untimed.
    pub block_start_times: Option<Vec<i64>>,
}

/// Immediate non-empty stored neighbours flanking each non-empty new block in a splice.
pub struct StoredNeighbours {
    /// Positions of non-empty new blocks inside `indices`.
    pub rows: Vec<usize>,
    /// Block index of each row's preceding non-empty block (`None` if none).
    pub previous: Vec<Option<usize>>,
    /// Block index of each row's following non-empty block (`None` if none).
    pub following: Vec<Option<usize>>,
    /// Whether `previous` is a carried-over stored block.
    pub stored_previous: Vec<bool>,
    /// Whether `following` is a carried-over stored block.
    pub stored_following: Vec<bool>,
    /// Last tick of each stored preceding block (`0` elsewhere).
    pub last_ticks: Vec<i64>,
    /// Uniform positive interval of each stored preceding block (`0` if irregular or none).
    pub steps: Vec<i64>,
}

/// Computes cumulative sample offsets from per-block sample counts.
pub fn sample_offsets(block_sizes: &[i64]) -> Vec<usize> {
    let mut offsets = Vec::with_capacity(block_sizes.len() + 1);
    offsets.push(0);
    let mut total = 0usize;
    for &s in block_sizes {
        total += s as usize;
        offsets.push(total);
    }
    offsets
}

/// Verifies that block and sample counts satisfy format limits.
pub fn check_group_counts(
    num_blocks: usize,
    num_samples: usize,
    block_sizes: Option<&[i64]>,
) -> Result<(), String> {
    if let Some(sizes) = block_sizes {
        if let Some(&max_size) = sizes.iter().max() {
            if max_size < 0 || max_size as usize > MAX_BLOCK_LEN {
                return Err(format!(
                    "a block holds at most {MAX_BLOCK_LEN} samples, got {max_size}"
                ));
            }
        }
    }
    if num_blocks > MAX_BLOCKS {
        return Err(format!(
            "a block group holds at most {MAX_BLOCKS} blocks, got {num_blocks}"
        ));
    }
    if num_samples > MAX_GROUP_SAMPLES {
        return Err(format!(
            "a block group holds at most {MAX_GROUP_SAMPLES} samples, got {num_samples}"
        ));
    }
    Ok(())
}

/// Encodes timestamps into `EncodedTimeColumns` and validates non-decreasing order.
pub fn encode_time_columns(
    ticks: &[i64],
    sample_offsets: &[usize],
    in_out_block_flags: &mut [u8],
) -> Result<EncodedTimeColumns, String> {
    if !ticks.is_empty() && ticks[0] == INT64_MIN {
        return Err("times contain NaT".to_string());
    }
    let num_blocks = sample_offsets.len() - 1;
    let mut tc = EncodedTimeColumns::allocate(num_blocks, ticks.len());
    encode_times(
        ticks,
        sample_offsets,
        in_out_block_flags,
        &mut tc.starts,
        &mut tc.steps,
        &mut tc.refs,
        &mut tc.residuals,
    )
    .map_err(|TimeEncodeError::Decreasing(idx)| decrease_error_message(ticks, idx))?;
    Ok(tc)
}

/// Builds per-block start timestamp ticks (`INT64_MIN` for empty blocks).
fn block_start_times(tc: &EncodedTimeColumns, block_sizes: &[i64]) -> Vec<i64> {
    tc.starts
        .iter()
        .zip(block_sizes.iter())
        .map(|(&start, &size)| if size > 0 { start } else { INT64_MIN })
        .collect()
}

/// Encodes flat block samples (and optional ticks) into in-memory value and time columns.
fn encode_columns(
    samples: &[f64],
    block_sizes: &[i64],
    params: &EncodeParams,
    ticks: Option<&[i64]>,
) -> Result<(EncodedValueColumns, Option<EncodedTimeColumns>), String> {
    encode_columns_holding(samples, block_sizes, params, ticks, Priors::default())
}

/// [`encode_columns`], holding the stored decisions `priors` offers where admissible.
fn encode_columns_holding(
    samples: &[f64],
    block_sizes: &[i64],
    params: &EncodeParams,
    ticks: Option<&[i64]>,
    priors: Priors<'_>,
) -> Result<(EncodedValueColumns, Option<EncodedTimeColumns>), String> {
    let num_blocks = block_sizes.len();
    let mut time_flags = vec![0u8; num_blocks];
    let time_columns = if let Some(t) = ticks {
        let offsets = sample_offsets(block_sizes);
        Some(encode_time_columns(t, &offsets, &mut time_flags)?)
    } else {
        None
    };
    let encoded = encode_value_columns_holding(
        samples,
        block_sizes,
        ticks.unwrap_or(&[]),
        if ticks.is_some() { &time_flags } else { &[] },
        params,
        priors,
    )?;
    Ok((encoded, time_columns))
}

/// Encodes and compresses a block group (untimed or timed, optional tag) in a single pure-Rust pass.
#[allow(clippy::too_many_arguments)]
pub fn encode_group(
    samples: &[f64],
    block_sizes: &[i64],
    ticks: Option<&[i64]>,
    time_unit: u8,
    time_error: f64,
    snap: bool,
    params: &EncodeParams,
    residual_layout: ResidualLayout,
    flush: bool,
    zstd_levels: &[i32],
    tag: Option<&str>,
) -> Result<EncodedGroup, DecodeError> {
    if let Some(tag) = tag {
        return encode_tagged_group(
            &[TaggedSeries {
                tag,
                samples,
                block_sizes,
                ticks,
                tolerance: None,
            }],
            time_unit,
            if snap { time_error } else { 0.0 },
            params,
            residual_layout,
            flush,
            zstd_levels,
            SeriesOrder::Input,
        )
        .map(|t| t.group);
    }

    check_group_counts(block_sizes.len(), samples.len(), Some(block_sizes))
        .map_err(DecodeError::InvalidFormat)?;

    if ticks.is_none() {
        let (payload, stats) = encode_untimed_group(
            samples,
            block_sizes,
            params,
            residual_layout,
            flush,
            zstd_levels,
        )
        .map_err(DecodeError::InvalidFormat)?;
        return Ok(EncodedGroup {
            payload,
            block_min: stats.block_min,
            block_max: stats.block_max,
            block_mean: stats.block_mean,
            block_start_times: None,
            tags: None,
            series_block_counts: None,
        });
    }

    let raw_ticks = ticks.unwrap();
    if raw_ticks.len() != samples.len() {
        return Err(DecodeError::InvalidFormat(format!(
            "ticks length {} does not match samples length {}",
            raw_ticks.len(),
            samples.len()
        )));
    }

    let snapped_storage;
    let effective_ticks: &[i64] = if snap && time_error > 0.0 {
        let offsets = sample_offsets(block_sizes);
        let (rounded, _) = snap_ticks(raw_ticks, &offsets, time_error, None, None, None)
            .map_err(DecodeError::InvalidFormat)?;
        if let Some(v) = rounded {
            snapped_storage = v;
            &snapped_storage
        } else {
            raw_ticks
        }
    } else {
        raw_ticks
    };

    let (encoded, time_columns) =
        encode_columns(samples, block_sizes, params, Some(effective_ticks))
            .map_err(DecodeError::InvalidFormat)?;
    let tc = time_columns
        .as_ref()
        .expect("timed encode produces time columns");
    let layout = compute_body_layout(&encoded.block_flags, &encoded.block_sizes);
    let body = write_body(&encoded, Some(tc), &layout).map_err(DecodeError::InvalidFormat)?;
    let payload = pack_body(
        body,
        &layout,
        block_sizes.len(),
        samples.len(),
        time_unit,
        residual_layout,
        flush,
        zstd_levels,
        None,
    )
    .map_err(DecodeError::InvalidFormat)?;

    let start_times = block_start_times(tc, block_sizes);
    Ok(EncodedGroup {
        payload,
        block_min: encoded.stats.block_min,
        block_max: encoded.stats.block_max,
        block_mean: encoded.stats.block_mean,
        block_start_times: Some(start_times),
        tags: None,
        series_block_counts: None,
    })
}

/// Reads and validates time metadata columns from `parsed`, unpacking residuals only for
/// `block_ids`.
pub fn read_parsed_time_columns(
    parsed: &ParsedGroup,
    block_ids: &[usize],
) -> Result<EncodedTimeColumns, DecodeError> {
    let mut tc = EncodedTimeColumns::allocate(parsed.header.num_blocks, parsed.header.num_samples);
    read_time_columns(
        &parsed.body,
        &parsed.layout,
        &mut tc.starts,
        &mut tc.steps,
        &mut tc.refs,
    )
    .map_err(|e| DecodeError::InvalidFormat(e.message()))?;
    if !block_ids.is_empty() {
        read_time_residuals(&parsed.body, &parsed.layout, block_ids, &mut tc.residuals);
    }
    Ok(tc)
}

/// Unpacks irregular time residuals and expands timestamps for `block_ids` into a group-sized
/// buffer.
pub fn expand_parsed_times(
    parsed: &ParsedGroup,
    time_columns: &mut EncodedTimeColumns,
    block_ids: &[usize],
) -> Result<Vec<i64>, DecodeError> {
    if !block_ids.is_empty() {
        read_time_residuals(
            &parsed.body,
            &parsed.layout,
            block_ids,
            &mut time_columns.residuals,
        );
    }
    let mut out_ticks = vec![0i64; parsed.header.num_samples];
    expand_times(
        parsed.block_flags(),
        &parsed.layout.sample_offsets,
        &time_columns.starts,
        &time_columns.steps,
        &time_columns.refs,
        &time_columns.residuals,
        block_ids,
        &mut out_ticks,
    )
    .map_err(|e| DecodeError::InvalidFormat(e.message()))?;
    Ok(out_ticks)
}

/// Returns the last timestamp of each non-empty block in `block_ids`.
pub fn last_ticks(
    parsed: &ParsedGroup,
    time_columns: &mut EncodedTimeColumns,
    block_ids: &[usize],
) -> Result<Vec<i64>, DecodeError> {
    if block_ids.is_empty() {
        return Ok(Vec::new());
    }
    let out_ticks = expand_parsed_times(parsed, time_columns, block_ids)?;
    Ok(block_ids
        .iter()
        .map(|&b| out_ticks[parsed.layout.sample_offsets[b + 1] - 1])
        .collect())
}

/// Returns `(last_ticks, steps)` for non-empty stored `blocks`, where `steps[i]` is the block's
/// positive uniform interval if regular with `>= 2` samples, else `0`.
pub fn stored_tails(
    parsed: &ParsedGroup,
    time_columns: &mut EncodedTimeColumns,
    blocks: &[usize],
) -> Result<(Vec<i64>, Vec<i64>), DecodeError> {
    let flags = parsed.block_flags();
    let mut last = vec![0i64; blocks.len()];
    let mut steps = vec![0i64; blocks.len()];
    let mut irregular_positions = Vec::new();
    let mut irregular_blocks = Vec::new();

    for (pos, &b) in blocks.iter().enumerate() {
        let regular = (flags[b] & BLOCK_FLAG_IRREGULAR_TIME) == 0;
        let size = parsed.block_sizes[b] as u64;
        let interval = (time_columns.steps[b] as u64).wrapping_mul(time_columns.refs[b]);
        if regular {
            last[pos] = (time_columns.starts[b] as u64)
                .wrapping_add(size.saturating_sub(1).wrapping_mul(interval))
                as i64;
            if size >= 2 && (interval as i64) > 0 {
                steps[pos] = interval as i64;
            }
        } else {
            irregular_positions.push(pos);
            irregular_blocks.push(b);
        }
    }

    if !irregular_blocks.is_empty() {
        let irr_last = last_ticks(parsed, time_columns, &irregular_blocks)?;
        for (pos, tick) in irregular_positions.into_iter().zip(irr_last) {
            last[pos] = tick;
        }
    }
    Ok((last, steps))
}

/// Finds the carried-over non-empty blocks immediately before and after each new non-empty block.
fn stored_neighbours(
    parsed: &ParsedGroup,
    time_columns: &mut EncodedTimeColumns,
    sizes: &[i64],
    indices: &[usize],
) -> Result<StoredNeighbours, DecodeError> {
    let num_old_blocks = parsed.header.num_blocks;
    let mut is_new = vec![false; sizes.len()];
    for &idx in indices {
        is_new[idx] = true;
    }
    let filled: Vec<usize> = sizes
        .iter()
        .enumerate()
        .filter_map(|(i, &s)| (s > 0).then_some(i))
        .collect();
    let rows: Vec<usize> = indices
        .iter()
        .enumerate()
        .filter_map(|(row, &idx)| (sizes[idx] > 0).then_some(row))
        .collect();

    let mut previous = Vec::with_capacity(rows.len());
    let mut following = Vec::with_capacity(rows.len());
    let mut stored_previous = Vec::with_capacity(rows.len());
    let mut stored_following = Vec::with_capacity(rows.len());
    let mut stored_prev_rows = Vec::new();
    let mut stored_prev_blocks = Vec::new();

    for (pos_in_rows, &row) in rows.iter().enumerate() {
        let pos = filled
            .binary_search(&indices[row])
            .expect("non-empty new block must be in filled");
        let prev = if pos > 0 { Some(filled[pos - 1]) } else { None };
        let next = if pos + 1 < filled.len() {
            Some(filled[pos + 1])
        } else {
            None
        };
        let is_stored_prev = prev.is_some_and(|p| !is_new[p]);
        let is_stored_next = next.is_some_and(|n| n < num_old_blocks && !is_new[n]);
        if is_stored_prev {
            stored_prev_rows.push(pos_in_rows);
            stored_prev_blocks.push(prev.unwrap());
        }
        previous.push(prev);
        following.push(next);
        stored_previous.push(is_stored_prev);
        stored_following.push(is_stored_next);
    }

    let mut last_ticks_vec = vec![0i64; rows.len()];
    let mut steps_vec = vec![0i64; rows.len()];
    if !stored_prev_blocks.is_empty() {
        let (tails, tail_steps) = stored_tails(parsed, time_columns, &stored_prev_blocks)?;
        for ((row_pos, t), s) in stored_prev_rows.into_iter().zip(tails).zip(tail_steps) {
            last_ticks_vec[row_pos] = t;
            steps_vec[row_pos] = s;
        }
    }

    Ok(StoredNeighbours {
        rows,
        previous,
        following,
        stored_previous,
        stored_following,
        last_ticks: last_ticks_vec,
        steps: steps_vec,
    })
}

/// Builds `snap_ticks` clock-continuation seeds from stored blocks preceding each new block.
pub fn stored_seeds(
    parsed: &ParsedGroup,
    time_columns: &mut EncodedTimeColumns,
    sizes: &[i64],
    indices: &[usize],
) -> Result<(StoredNeighbours, Vec<i64>, Vec<i64>), DecodeError> {
    let neighbours = stored_neighbours(parsed, time_columns, sizes, indices)?;
    let mut seed_ticks = vec![INT64_MIN; indices.len()];
    let mut seed_steps = vec![0i64; indices.len()];
    for (pos, &row) in neighbours.rows.iter().enumerate() {
        if neighbours.stored_previous[pos] {
            seed_ticks[row] = neighbours.last_ticks[pos];
            seed_steps[row] = neighbours.steps[pos];
        }
    }
    Ok((neighbours, seed_ticks, seed_steps))
}

/// Computes the maximum tick displacement `time_error * slack * mean_interval` of a stored block.
fn stored_allowance(
    parsed: &ParsedGroup,
    time_columns: &mut EncodedTimeColumns,
    block_idx: usize,
    time_error: f64,
) -> Result<f64, DecodeError> {
    let size = parsed.block_sizes[block_idx] as usize;
    if size < 2 {
        return Ok(0.0);
    }
    let mean = if (parsed.block_flags()[block_idx] & BLOCK_FLAG_IRREGULAR_TIME) == 0 {
        (time_columns.steps[block_idx] as f64) * (time_columns.refs[block_idx] as f64)
    } else {
        let last = last_ticks(parsed, time_columns, &[block_idx])?[0];
        ((last as i128 - time_columns.starts[block_idx] as i128) as f64) / ((size - 1) as f64)
    };
    Ok(time_error * TIME_ERROR_SLACK * mean)
}

/// Clamps rounded new blocks against adjacent immutable stored blocks when overlap is within
/// rounding slack.
#[allow(clippy::too_many_arguments)]
fn clamp_to_neighbours(
    parsed: &ParsedGroup,
    time_columns: &mut EncodedTimeColumns,
    neighbours: &StoredNeighbours,
    new_offsets: &[usize],
    moves: &[i64],
    time_error: f64,
    raw_ticks: &[i64],
    in_out_ticks: &mut [i64],
) -> Result<(), DecodeError> {
    for (row, &new_idx) in neighbours.rows.iter().enumerate() {
        let first = new_offsets[new_idx];
        let end = new_offsets[new_idx + 1];
        let block = &mut in_out_ticks[first..end];
        if neighbours.stored_previous[row] && block[0] < neighbours.last_ticks[row] {
            let floor = neighbours.last_ticks[row];
            let stored = stored_allowance(
                parsed,
                time_columns,
                neighbours.previous[row].unwrap(),
                time_error,
            )?;
            let budget = (moves[new_idx] as f64).max(stored);
            if (raw_ticks[first] as f64) >= (floor as f64) - budget {
                for t in block.iter_mut() {
                    if *t < floor {
                        *t = floor;
                    }
                }
            }
        }
        if neighbours.stored_following[row] {
            let following = neighbours.following[row].unwrap();
            let ceiling = time_columns.starts[following];
            if block[block.len() - 1] > ceiling {
                let stored = stored_allowance(parsed, time_columns, following, time_error)?;
                let budget = (moves[new_idx] as f64).max(stored);
                if (raw_ticks[end - 1] as f64) <= (ceiling as f64) + budget {
                    for t in block.iter_mut() {
                        if *t > ceiling {
                            *t = ceiling;
                        }
                    }
                }
            }
        }
    }
    Ok(())
}

/// Verifies non-decreasing timestamps across every boundary touching a newly spliced block.
fn check_spliced_order(
    parsed: &ParsedGroup,
    time_columns: &mut EncodedTimeColumns,
    block_sizes: &[i64],
    block_starts: &[i64],
    is_new: &[bool],
    new_last_ticks: &[i64],
) -> Result<(), DecodeError> {
    let filled: Vec<usize> = block_sizes
        .iter()
        .enumerate()
        .filter_map(|(i, &s)| (s > 0).then_some(i))
        .collect();
    if filled.len() < 2 {
        return Ok(());
    }
    let mut pairs = Vec::new();
    let mut carried_prev = Vec::new();
    for pair_idx in 0..filled.len() - 1 {
        let prev = filled[pair_idx];
        let next = filled[pair_idx + 1];
        if is_new[prev] || is_new[next] {
            pairs.push((prev, next));
            if !is_new[prev] {
                carried_prev.push(prev);
            }
        }
    }
    let carried_last = last_ticks(parsed, time_columns, &carried_prev)?;
    let mut carried_iter = carried_last.into_iter();
    for (prev, next) in pairs {
        let prev_last = if is_new[prev] {
            new_last_ticks[prev]
        } else {
            carried_iter.next().unwrap()
        };
        if block_starts[next] < prev_last {
            return Err(DecodeError::InvalidFormat(format!(
                "times must be non-decreasing: block {next} starts at {}, below block {prev}'s last time {prev_last}",
                block_starts[next]
            )));
        }
    }
    Ok(())
}

/// Returns a no-op `UpdatedGroup` preserving `payload` with empty block arrays.
pub fn empty_update(payload: &[u8], parsed: &ParsedGroup) -> UpdatedGroup {
    UpdatedGroup {
        payload: payload.to_vec(),
        indices: Vec::new(),
        block_min: Vec::new(),
        block_max: Vec::new(),
        block_mean: Vec::new(),
        block_start_times: if parsed.has_time() {
            Some(Vec::new())
        } else {
            None
        },
    }
}

/// Replaces or appends blocks in `parsed`, copying all untouched blocks verbatim at the byte
/// level.
#[allow(clippy::too_many_arguments)]
pub fn splice_group(
    parsed: &ParsedGroup,
    indices: &[usize],
    samples: &[f64],
    block_sizes: &[i64],
    ticks: Option<&[i64]>,
    time_error: f64,
    snap: bool,
    params: &EncodeParams,
    residual_layout: ResidualLayout,
    flush: bool,
    zstd_levels: &[i32],
    mut old_time_columns: Option<EncodedTimeColumns>,
) -> Result<UpdatedGroup, DecodeError> {
    if parsed.header.num_series > 1 {
        return Err(DecodeError::InvalidFormat(
            "updating a block group of several series is not supported yet".to_string(),
        ));
    }
    let num_old_blocks = parsed.header.num_blocks;
    let num_blocks = if let Some(&last_idx) = indices.last() {
        num_old_blocks.max(last_idx + 1)
    } else {
        num_old_blocks
    };
    check_group_counts(num_blocks, 0, None).map_err(DecodeError::InvalidFormat)?;

    // Fill any skipped indices past `num_old_blocks` with empty blocks.
    let (merged_indices, merged_block_sizes): (Vec<usize>, Vec<i64>) =
        if num_blocks > num_old_blocks {
            let mut present = vec![false; num_blocks - num_old_blocks];
            for &idx in indices {
                if idx >= num_old_blocks {
                    present[idx - num_old_blocks] = true;
                }
            }
            if present.iter().all(|&p| p) {
                (indices.to_vec(), block_sizes.to_vec())
            } else {
                let mut out_idx = Vec::with_capacity(indices.len() + (num_blocks - num_old_blocks));
                let mut out_sz = Vec::with_capacity(out_idx.capacity());
                let mut src_pos = 0usize;
                for &idx in indices {
                    if idx < num_old_blocks {
                        out_idx.push(idx);
                        out_sz.push(block_sizes[src_pos]);
                        src_pos += 1;
                    } else {
                        break;
                    }
                }
                for block_idx in num_old_blocks..num_blocks {
                    out_idx.push(block_idx);
                    if src_pos < indices.len() && indices[src_pos] == block_idx {
                        out_sz.push(block_sizes[src_pos]);
                        src_pos += 1;
                    } else {
                        out_sz.push(0);
                    }
                }
                (out_idx, out_sz)
            }
        } else {
            (indices.to_vec(), block_sizes.to_vec())
        };

    let mut sizes = vec![0i64; num_blocks];
    sizes[..num_old_blocks].copy_from_slice(&parsed.block_sizes);
    for (&idx, &sz) in merged_indices.iter().zip(merged_block_sizes.iter()) {
        sizes[idx] = sz;
    }
    let num_samples: usize = sizes.iter().map(|&s| s as usize).sum();
    check_group_counts(num_blocks, num_samples, None).map_err(DecodeError::InvalidFormat)?;

    let new_offsets = sample_offsets(&merged_block_sizes);

    let clamped_ticks_storage;
    let effective_ticks: Option<&[i64]> = if let Some(raw_ticks) = ticks {
        if snap && time_error > 0.0 {
            if old_time_columns.is_none() {
                old_time_columns = Some(read_parsed_time_columns(parsed, &[])?);
            }
            let tc = old_time_columns.as_mut().unwrap();
            let (neighbours, seed_ticks, seed_steps) =
                stored_seeds(parsed, tc, &sizes, &merged_indices)?;
            let (rounded, moves) = snap_ticks(
                raw_ticks,
                &new_offsets,
                time_error,
                Some(&seed_ticks),
                Some(&seed_steps),
                None,
            )
            .map_err(DecodeError::InvalidFormat)?;
            let mut working = rounded.unwrap_or_else(|| raw_ticks.to_vec());
            clamp_to_neighbours(
                parsed,
                tc,
                &neighbours,
                &new_offsets,
                &moves,
                time_error,
                raw_ticks,
                &mut working,
            )?;
            clamped_ticks_storage = working;
            Some(&clamped_ticks_storage)
        } else {
            Some(raw_ticks)
        }
    } else {
        None
    };

    let (new_values, new_time_columns) =
        encode_columns(samples, &merged_block_sizes, params, effective_ticks)
            .map_err(DecodeError::InvalidFormat)?;

    if let Some(eff_ticks) = effective_ticks {
        let new_tc = new_time_columns
            .as_ref()
            .expect("timed splice produces time columns");
        if old_time_columns.is_none() {
            old_time_columns = Some(read_parsed_time_columns(parsed, &[])?);
        }
        let old_tc = old_time_columns.as_mut().unwrap();
        let mut is_new = vec![false; num_blocks];
        for &idx in &merged_indices {
            is_new[idx] = true;
        }
        let mut starts = vec![0i64; num_blocks];
        starts[..num_old_blocks].copy_from_slice(&old_tc.starts);
        for (rank, &idx) in merged_indices.iter().enumerate() {
            starts[idx] = new_tc.starts[rank];
        }
        let mut new_last_ticks = vec![0i64; num_blocks];
        for (rank, &idx) in merged_indices.iter().enumerate() {
            if merged_block_sizes[rank] > 0 {
                new_last_ticks[idx] = eff_ticks[new_offsets[rank + 1] - 1];
            }
        }
        check_spliced_order(parsed, old_tc, &sizes, &starts, &is_new, &new_last_ticks)?;
    }

    let old_body_cow = normalized_byte_plane_body(parsed);
    let old_body_slice: &[u8] = &old_body_cow;

    let old_starts = old_time_columns.as_ref().map(|tc| tc.starts.as_slice());
    let (mut body, layout) = splice_body(
        old_body_slice,
        &parsed.layout,
        old_starts,
        &merged_indices,
        &new_values,
        new_time_columns.as_ref(),
        &new_offsets,
    )
    .map_err(DecodeError::InvalidFormat)?;

    let escaped_values = splice_escaped_values(
        &parsed.escaped_values,
        &parsed.escape_offsets,
        num_old_blocks,
        num_blocks,
        &merged_indices,
        &new_values.block_flags,
        &new_values.sample_codes,
        &new_values.escaped_values,
        &new_offsets,
    );
    if !escaped_values.is_empty() {
        let base = body.len();
        body.resize(base + BYTES_PER_ESCAPED_VALUE * escaped_values.len(), 0);
        write_escaped_values(&escaped_values, &mut body[base..]);
    }

    // A tagged group keeps its (single) series' tag; its block count follows the update.
    let series = parsed
        .series
        .as_ref()
        .map(|t| SeriesTable::new(t.tags.clone(), vec![num_blocks]));
    let payload = pack_body(
        body,
        &layout,
        num_blocks,
        num_samples,
        parsed.header.time_unit,
        residual_layout,
        flush,
        zstd_levels,
        series.as_ref(),
    )
    .map_err(DecodeError::InvalidFormat)?;

    let start_times = new_time_columns
        .as_ref()
        .map(|tc| block_start_times(tc, &merged_block_sizes));

    Ok(UpdatedGroup {
        payload,
        indices: merged_indices.into_iter().map(|i| i as i64).collect(),
        block_min: new_values.stats.block_min,
        block_max: new_values.stats.block_max,
        block_mean: new_values.stats.block_mean,
        block_start_times: start_times,
    })
}

/// Decompresses `payload` and splices replacement/appended blocks into it.
#[allow(clippy::too_many_arguments)]
pub fn update_group(
    payload: &[u8],
    indices: &[i64],
    samples: &[f64],
    block_sizes: &[i64],
    ticks: Option<&[i64]>,
    time_error: f64,
    params: &EncodeParams,
    residual_layout: ResidualLayout,
    flush: bool,
    zstd_levels: &[i32],
) -> Result<UpdatedGroup, DecodeError> {
    let parsed = decompress_body(payload)?;
    if parsed.header.num_series > 1 {
        return Err(DecodeError::InvalidFormat(
            "updating a block group of several series is not supported yet".to_string(),
        ));
    }
    if parsed.has_time() != ticks.is_some() {
        return Err(DecodeError::InvalidFormat(if parsed.has_time() {
            "the block group has a time axis: times are required".to_string()
        } else {
            "the block group has no time axis: times must be None".to_string()
        }));
    }
    if indices.is_empty() {
        return Ok(empty_update(payload, &parsed));
    }
    if indices.len() != block_sizes.len() {
        return Err(DecodeError::InvalidFormat(
            "indices and block_sizes must have the same length".to_string(),
        ));
    }
    let mut usize_indices = Vec::with_capacity(indices.len());
    for (pos, &idx) in indices.iter().enumerate() {
        if idx < 0 || idx as usize >= MAX_BLOCKS {
            return Err(DecodeError::InvalidFormat(format!(
                "a block group holds at most {MAX_BLOCKS} blocks, got block index {idx}"
            )));
        }
        if pos > 0 && idx <= indices[pos - 1] {
            return Err(DecodeError::InvalidFormat(
                "indices must be strictly increasing".to_string(),
            ));
        }
        usize_indices.push(idx as usize);
    }
    splice_group(
        &parsed,
        &usize_indices,
        samples,
        block_sizes,
        ticks,
        time_error,
        true,
        params,
        residual_layout,
        flush,
        zstd_levels,
        None,
    )
}

// ======================================================================================
// Tagged (multi-series) block groups
// ======================================================================================

/// One tagged series to encode into a tagged block group.
#[derive(Clone, Copy)]
pub struct TaggedSeries<'a> {
    /// The series' tag (unique within the group, 1..=255 UTF-8 bytes, no NUL).
    pub tag: &'a str,
    /// Its samples, in block order.
    pub samples: &'a [f64],
    /// Its block sizes, summing to `samples.len()`.
    pub block_sizes: &'a [i64],
    /// Its timestamps (all series of a group are timed, or none).
    pub ticks: Option<&'a [i64]>,
    /// Optional per-series `(tolerance_exp, tol_step)` overriding `EncodeParams`.
    pub tolerance: Option<(i16, f64)>,
}

/// Order in which a tagged group stores its series (any order decodes).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SeriesOrder {
    /// The caller's order.
    Input,
    /// Bytewise by tag.
    Tag,
    /// By residual shape: 95th-percentile then mean residual bit width, then tag.
    Shape,
}

impl SeriesOrder {
    /// Parses `"input"`, `"tag"`, or `"shape"`.
    pub fn parse(name: &str) -> Result<Self, String> {
        match name {
            "input" => Ok(SeriesOrder::Input),
            "tag" => Ok(SeriesOrder::Tag),
            "shape" => Ok(SeriesOrder::Shape),
            _ => Err(format!("unknown series order {name:?}")),
        }
    }
}

/// Result of encoding a tagged block group.
#[derive(Debug, Clone)]
pub struct EncodedTaggedGroup {
    /// The group, with per-block statistics in stored block order.
    pub group: EncodedGroup,
    /// For each stored series, its index in the caller's input.
    pub series_order: Vec<usize>,
}

/// `(p95 bit width, mean bit width in 1/1024 bits)` of a series' zigzagged residuals: its shape
/// sort key, computed in a single O(n) pass over a 17-bin histogram.
fn residual_shape(residuals: &[i16]) -> (u32, u64) {
    let mut histogram = [0usize; 17];
    let mut total_bits = 0u64;
    for &r in residuals {
        let bits = 16 - zigzag(r).leading_zeros();
        histogram[bits as usize] += 1;
        total_bits += u64::from(bits);
    }
    let n = residuals.len();
    if n == 0 {
        return (0, 0);
    }
    let target = (n * 95).div_ceil(100);
    let mut seen = 0;
    let mut p95 = 0;
    for (bits, &count) in histogram.iter().enumerate() {
        seen += count;
        if seen >= target {
            p95 = bits as u32;
            break;
        }
    }
    (p95, total_bits * 1024 / n as u64)
}

/// Encodes several tagged series into one block group, stored in `order`.
#[allow(clippy::too_many_arguments)]
pub fn encode_tagged_group(
    series: &[TaggedSeries],
    time_unit: u8,
    time_error: f64,
    params: &EncodeParams,
    residual_layout: ResidualLayout,
    flush: bool,
    zstd_levels: &[i32],
    order: SeriesOrder,
) -> Result<EncodedTaggedGroup, DecodeError> {
    let err = DecodeError::InvalidFormat;
    if series.is_empty() || series.len() > MAX_SERIES {
        return Err(err(format!(
            "a tagged block group holds 1 to {MAX_SERIES} series, got {}",
            series.len()
        )));
    }
    let timed = series[0].ticks.is_some();
    if timed && !(1..=MAX_VALID_TIME_UNIT).contains(&time_unit) {
        return Err(err(format!("invalid time_unit code {time_unit}")));
    }
    let mut seen = std::collections::HashSet::with_capacity(series.len());
    for s in series {
        check_tag(s.tag).map_err(err)?;
        if !seen.insert(s.tag) {
            return Err(err(format!("series tag {:?} appears twice", s.tag)));
        }
        if s.ticks.is_some() != timed {
            return Err(err("all series must have times, or none".to_string()));
        }
        if let Some(t) = s.ticks {
            if t.len() != s.samples.len() {
                return Err(err(format!(
                    "series {:?}: {} times for {} samples",
                    s.tag,
                    t.len(),
                    s.samples.len()
                )));
            }
        }
        check_group_counts(s.block_sizes.len(), s.samples.len(), Some(s.block_sizes))
            .map_err(|e| err(format!("series {:?}: {e}", s.tag)))?;
    }
    let num_blocks: usize = series.iter().map(|s| s.block_sizes.len()).sum();
    let num_samples: usize = series.iter().map(|s| s.samples.len()).sum();
    check_group_counts(num_blocks, num_samples, None).map_err(err)?;

    // Encode each series on its own (blocks are independent; times are per series).
    let mut encoded = Vec::with_capacity(series.len());
    for s in series {
        let snapped;
        let ticks = match s.ticks {
            Some(t) if time_error > 0.0 => {
                let offsets = sample_offsets(s.block_sizes);
                let (rounded, _) = snap_ticks(t, &offsets, time_error, None, None, None)
                    .map_err(|e| err(format!("series {:?}: {e}", s.tag)))?;
                snapped = rounded;
                Some(snapped.as_deref().unwrap_or(t))
            }
            other => other,
        };
        let series_params = match s.tolerance {
            Some((tolerance_exp, tol_step)) => EncodeParams {
                tolerance_exp,
                tol_step,
                ..*params
            },
            None => *params,
        };
        let cols = encode_columns(s.samples, s.block_sizes, &series_params, ticks)
            .map_err(|e| err(format!("series {:?}: {e}", s.tag)))?;
        encoded.push(cols);
    }

    let mut series_order: Vec<usize> = (0..series.len()).collect();
    match order {
        SeriesOrder::Input => {}
        SeriesOrder::Tag => series_order.sort_by(|&a, &b| series[a].tag.cmp(series[b].tag)),
        SeriesOrder::Shape => {
            let keys: Vec<(u32, u64)> = encoded
                .iter()
                .map(|(v, _)| residual_shape(&v.residuals))
                .collect();
            series_order
                .sort_by(|&a, &b| keys[a].cmp(&keys[b]).then(series[a].tag.cmp(series[b].tag)));
        }
    }

    // Collect only per-block metadata and stats in stored order (avoiding a group-sized copy of
    // per-sample residuals, sample codes, and time residuals).
    let mut all_block_flags = Vec::with_capacity(num_blocks);
    let mut all_block_sizes = Vec::with_capacity(num_blocks);
    let mut block_min = Vec::with_capacity(num_blocks);
    let mut block_max = Vec::with_capacity(num_blocks);
    let mut block_mean = Vec::with_capacity(num_blocks);
    let mut all_start_times = timed.then(|| Vec::with_capacity(num_blocks));
    let mut table = SeriesTable::new(
        Vec::with_capacity(series.len()),
        Vec::with_capacity(series.len()),
    );
    for &idx in &series_order {
        let (v, t) = &encoded[idx];
        all_block_flags.extend_from_slice(&v.block_flags);
        all_block_sizes.extend_from_slice(&v.block_sizes);
        block_min.extend_from_slice(&v.stats.block_min);
        block_max.extend_from_slice(&v.stats.block_max);
        block_mean.extend_from_slice(&v.stats.block_mean);
        if let (Some(starts_out), Some(tc)) = (all_start_times.as_mut(), t.as_ref()) {
            for (&start, &sz) in tc.starts.iter().zip(v.block_sizes.iter()) {
                starts_out.push(if sz > 0 { start } else { INT64_MIN });
            }
        }
        table.tags.push(series[idx].tag.to_string());
        table.block_counts.push(v.block_sizes.len());
    }

    let mut layout = compute_body_layout(&all_block_flags, &all_block_sizes);
    layout.set_series(&table.block_counts);
    let encoded_refs: Vec<(&EncodedValueColumns, Option<&EncodedTimeColumns>)> =
        encoded.iter().map(|(v, t)| (v, t.as_ref())).collect();
    let body = write_body_from_series(&encoded_refs, &series_order, timed, &layout).map_err(err)?;
    let payload = pack_body(
        body,
        &layout,
        num_blocks,
        num_samples,
        if timed { time_unit } else { 0 },
        residual_layout,
        flush,
        zstd_levels,
        Some(&table),
    )
    .map_err(err)?;
    Ok(EncodedTaggedGroup {
        group: EncodedGroup {
            payload,
            block_min,
            block_max,
            block_mean,
            block_start_times: all_start_times,
            tags: Some(table.tags),
            series_block_counts: Some(table.block_counts),
        },
        series_order,
    })
}

struct TimeMetadata {
    starts: Vec<i64>,
    steps: Vec<i64>,
    refs: Vec<u64>,
}

/// Reads only the per-block time metadata (`starts`, `steps`, `refs`) without allocating a
/// per-sample `residuals` buffer.
/// Last tick of a regular-time block, `start + (len - 1) * step * reference`, rejecting the
/// negative steps and int64 overflow that `expand_times` rejects, so splicing never trusts
/// time metadata the decoder wouldn't (a corrupt payload overflowed even i128 here).
fn regular_last_tick(
    block_idx: usize,
    start: i64,
    step: i64,
    reference: u64,
    len: i64,
) -> Result<i64, DecodeError> {
    if step < 0 {
        return Err(DecodeError::InvalidFormat(format!(
            "block {block_idx}: negative time step"
        )));
    }
    (len.max(1) as u128 - 1)
        .checked_mul(step as u128)
        .and_then(|d| d.checked_mul(u128::from(reference)))
        .and_then(|d| i128::try_from(d).ok())
        .and_then(|d| i64::try_from(i128::from(start) + d).ok())
        .ok_or_else(|| {
            DecodeError::InvalidFormat(format!("block {block_idx}: times overflow int64"))
        })
}

fn read_parsed_time_metadata(parsed: &ParsedGroup) -> Result<TimeMetadata, DecodeError> {
    let n = parsed.header.num_blocks;
    let mut starts = vec![0i64; n];
    let mut steps = vec![0i64; n];
    let mut refs = vec![0u64; n];
    read_time_columns(
        &parsed.body,
        &parsed.layout,
        &mut starts,
        &mut steps,
        &mut refs,
    )
    .map_err(|e| DecodeError::InvalidFormat(e.message()))?;
    Ok(TimeMetadata {
        starts,
        steps,
        refs,
    })
}

/// Normalizes a `ParsedGroup`'s body to canonical byte-planes (zero-copy when already byte-planed).
fn normalized_byte_plane_body<'a>(parsed: &'a ParsedGroup) -> std::borrow::Cow<'a, [u8]> {
    if let Some(table) = parsed.series.as_ref() {
        if table.byte_planes.iter().all(|&b| b) {
            std::borrow::Cow::Borrowed(&parsed.body)
        } else if table.byte_planes.iter().all(|&b| !b) {
            std::borrow::Cow::Owned(to_byte_planes(
                &parsed.body,
                parsed.block_sizes.len(),
                parsed.layout.total_plane_bytes(),
                parsed.has_time(),
            ))
        } else {
            let bounds = table.plane_bounds(&parsed.layout.plane_byte_offsets);
            std::borrow::Cow::Owned(to_byte_planes_mixed(
                &parsed.body,
                parsed.block_sizes.len(),
                parsed.layout.total_plane_bytes(),
                parsed.has_time(),
                &bounds,
                &table.byte_planes,
            ))
        }
    } else if parsed.header.byte_planes {
        std::borrow::Cow::Borrowed(&parsed.body)
    } else {
        std::borrow::Cow::Owned(to_byte_planes(
            &parsed.body,
            parsed.block_sizes.len(),
            parsed.layout.total_plane_bytes(),
            parsed.has_time(),
        ))
    }
}

/// Losslessly demultiplexes a tagged block group into one standalone block group per requested
/// series, copying encoded block columns verbatim without decoding or re-quantizing samples.
#[allow(clippy::too_many_arguments)]
pub fn split_tagged_group(
    payload: &[u8],
    tags_filter: Option<&[&str]>,
    residual_layout: ResidualLayout,
    flush: bool,
    zstd_levels: &[i32],
    keep_tag: bool,
) -> Result<Vec<(String, Vec<u8>)>, DecodeError> {
    let err = DecodeError::InvalidFormat;
    let parsed = decompress_body(payload)?;
    let Some(table) = parsed.series.as_ref() else {
        return Err(err("the block group is untagged".to_string()));
    };

    let mut offsets = Vec::with_capacity(table.block_counts.len() + 1);
    offsets.push(0usize);
    for &c in &table.block_counts {
        offsets.push(offsets.last().unwrap() + c);
    }

    let selected: Vec<usize> = match tags_filter {
        None => (0..table.tags.len()).collect(),
        Some(wanted) => {
            let index: std::collections::HashMap<&str, usize> = table
                .tags
                .iter()
                .enumerate()
                .map(|(i, t)| (t.as_str(), i))
                .collect();
            let mut seen = std::collections::HashSet::with_capacity(wanted.len());
            let mut out = Vec::with_capacity(wanted.len());
            for &tag in wanted {
                let Some(&idx) = index.get(tag) else {
                    return Err(err(format!("unknown series tag {tag:?}")));
                };
                if seen.insert(idx) {
                    out.push(idx);
                }
            }
            out
        }
    };

    let has_time = parsed.has_time();
    let body_cow = normalized_byte_plane_body(&parsed);
    let time_starts_vec = if has_time {
        Some(read_parsed_time_metadata(&parsed)?.starts)
    } else {
        None
    };
    let time_starts = time_starts_vec.as_deref();

    let mut results = Vec::with_capacity(selected.len());
    for idx in selected {
        let b0 = offsets[idx];
        let b1 = offsets[idx + 1];
        let num_blocks = b1 - b0;
        let num_samples: usize = parsed.block_sizes[b0..b1].iter().map(|&s| s as usize).sum();
        let slice = BlockSlice {
            body: &body_cow,
            layout: &parsed.layout,
            block_flags: parsed.block_flags(),
            block_sizes: &parsed.block_sizes,
            time_starts,
            escaped_values: &parsed.escaped_values,
            escape_offsets: &parsed.escape_offsets,
            start_block: b0,
            end_block: b1,
        };
        let (out_body, out_layout) = copy_block_ranges(&[slice], has_time);
        let tag = table.tags[idx].clone();
        let series_table = keep_tag.then(|| SeriesTable::new(vec![tag.clone()], vec![num_blocks]));
        let out_payload = pack_body(
            out_body,
            &out_layout,
            num_blocks,
            num_samples,
            parsed.header.time_unit,
            residual_layout,
            flush,
            zstd_levels,
            series_table.as_ref(),
        )
        .map_err(err)?;
        results.push((tag, out_payload));
    }
    Ok(results)
}

/// Losslessly slices a contiguous range of blocks `[start_block, end_block)` from a single-series
/// or untagged block group without decoding or re-quantizing.
pub fn slice_group_blocks(
    payload: &[u8],
    start_block: usize,
    end_block: usize,
    residual_layout: ResidualLayout,
    flush: bool,
    zstd_levels: &[i32],
) -> Result<Vec<u8>, DecodeError> {
    let err = DecodeError::InvalidFormat;
    let parsed = decompress_body(payload)?;
    if parsed.series.as_ref().is_some_and(|t| t.tags.len() > 1) {
        return Err(err(
            "cannot slice blocks from a group of several series; call split_tagged first"
                .to_string(),
        ));
    }
    let total_blocks = parsed.block_sizes.len();
    if start_block > end_block || end_block > total_blocks {
        return Err(err(format!(
            "block slice [{start_block}, {end_block}) out of range for {total_blocks} blocks"
        )));
    }
    let has_time = parsed.has_time();
    let body_cow = normalized_byte_plane_body(&parsed);
    let time_starts_vec = if has_time {
        Some(read_parsed_time_metadata(&parsed)?.starts)
    } else {
        None
    };
    let slice = BlockSlice {
        body: &body_cow,
        layout: &parsed.layout,
        block_flags: parsed.block_flags(),
        block_sizes: &parsed.block_sizes,
        time_starts: time_starts_vec.as_deref(),
        escaped_values: &parsed.escaped_values,
        escape_offsets: &parsed.escape_offsets,
        start_block,
        end_block,
    };
    let num_blocks = end_block - start_block;
    let num_samples: usize = parsed.block_sizes[start_block..end_block]
        .iter()
        .map(|&s| s as usize)
        .sum();
    let (out_body, out_layout) = copy_block_ranges(&[slice], has_time);
    let series_table = parsed
        .series
        .as_ref()
        .map(|t| SeriesTable::new(t.tags.clone(), vec![num_blocks]));
    pack_body(
        out_body,
        &out_layout,
        num_blocks,
        num_samples,
        parsed.header.time_unit,
        residual_layout,
        flush,
        zstd_levels,
        series_table.as_ref(),
    )
    .map_err(err)
}

/// Losslessly concatenates one or more single-series (or untagged) block groups into a single
/// block group, copying encoded block columns verbatim without decoding or re-quantizing.
///
/// Requires all inputs to share the same `time_unit`, the same tag (or all untagged), and
/// (when timed) non-decreasing, non-overlapping timestamps across group boundaries.
pub fn concat_groups(
    payloads: &[&[u8]],
    residual_layout: ResidualLayout,
    flush: bool,
    zstd_levels: &[i32],
) -> Result<Vec<u8>, DecodeError> {
    let err = DecodeError::InvalidFormat;
    if payloads.is_empty() {
        return Err(err("concat requires at least one block group".to_string()));
    }

    let mut parsed_list = Vec::with_capacity(payloads.len());
    for &p in payloads {
        let parsed = decompress_body(p)?;
        if parsed.series.as_ref().is_some_and(|t| t.tags.len() > 1) {
            return Err(err(
                "concat does not support groups of several series; call split_tagged first"
                    .to_string(),
            ));
        }
        parsed_list.push(parsed);
    }

    let time_unit = parsed_list[0].header.time_unit;
    let has_time = time_unit != 0;
    let first_tag: Option<&str> = parsed_list[0]
        .series
        .as_ref()
        .and_then(|t| t.tags.first().map(String::as_str));

    let mut total_blocks = 0usize;
    let mut total_samples = 0usize;
    let mut time_starts_list: Vec<Option<Vec<i64>>> = Vec::with_capacity(parsed_list.len());
    let mut prev_last_tick: Option<i64> = None;

    for parsed in &parsed_list {
        if parsed.header.time_unit != time_unit {
            return Err(err(
                "all groups in concat must have the same time_unit".to_string()
            ));
        }
        let tag = parsed
            .series
            .as_ref()
            .and_then(|t| t.tags.first().map(String::as_str));
        if tag != first_tag {
            return Err(err(
                "all groups in concat must have the same tag (or all be untagged)".to_string(),
            ));
        }
        total_blocks = total_blocks.saturating_add(parsed.block_sizes.len());
        total_samples = total_samples.saturating_add(parsed.header.num_samples);
        check_group_counts(total_blocks, total_samples, None).map_err(err)?;
        if has_time {
            let TimeMetadata {
                starts,
                steps,
                refs,
            } = read_parsed_time_metadata(parsed)?;
            if let Some(first_b) = parsed.block_sizes.iter().position(|&s| s > 0) {
                let first_start = starts[first_b];
                if let Some(prev) = prev_last_tick {
                    if first_start < prev {
                        return Err(err(format!(
                            "concat requires non-overlapping, non-decreasing timestamps across groups ({first_start} < {prev})"
                        )));
                    }
                }
                let last_b = parsed
                    .block_sizes
                    .iter()
                    .rposition(|&s| s > 0)
                    .expect("has at least one non-empty block");
                let last_t = if (parsed.block_flags()[last_b] & BLOCK_FLAG_IRREGULAR_TIME) == 0 {
                    regular_last_tick(
                        last_b,
                        starts[last_b],
                        steps[last_b],
                        refs[last_b],
                        parsed.block_sizes[last_b],
                    )?
                } else {
                    let mut tc = read_parsed_time_columns(parsed, &[last_b])?;
                    last_ticks(parsed, &mut tc, &[last_b])?[0]
                };
                prev_last_tick = Some(last_t);
            }
            time_starts_list.push(Some(starts));
        } else {
            time_starts_list.push(None);
        }
    }

    let body_cows: Vec<std::borrow::Cow<'_, [u8]>> =
        parsed_list.iter().map(normalized_byte_plane_body).collect();
    let mut slices = Vec::with_capacity(parsed_list.len());
    for ((parsed, body_cow), starts_opt) in parsed_list
        .iter()
        .zip(body_cows.iter())
        .zip(time_starts_list.iter())
    {
        slices.push(BlockSlice {
            body: body_cow,
            layout: &parsed.layout,
            block_flags: parsed.block_flags(),
            block_sizes: &parsed.block_sizes,
            time_starts: starts_opt.as_deref(),
            escaped_values: &parsed.escaped_values,
            escape_offsets: &parsed.escape_offsets,
            start_block: 0,
            end_block: parsed.block_sizes.len(),
        });
    }

    let (out_body, out_layout) = copy_block_ranges(&slices, has_time);
    let series_table = first_tag.map(|t| SeriesTable::new(vec![t.to_string()], vec![total_blocks]));
    pack_body(
        out_body,
        &out_layout,
        total_blocks,
        total_samples,
        time_unit,
        residual_layout,
        flush,
        zstd_levels,
        series_table.as_ref(),
    )
    .map_err(err)
}

/// Block sizing strategy for freshly encoded regions in `upsert_group`.
#[derive(Clone, Debug)]
pub enum BlockSizing {
    /// Fixed maximum samples per block (1..=65,535).
    Fixed(usize),
    /// Epoch-aligned time-block sizing (matching Python `TimeBlockSizing`).
    Time {
        preferred_size: usize,
        preferred_durations: Vec<i64>,
        max_block_len: usize,
    },
}

fn bucket_counts_for_duration(ticks: &[i64], duration: i64) -> Vec<i64> {
    let mut counts = Vec::new();
    if ticks.is_empty() {
        return counts;
    }
    let mut prev_bucket = ticks[0].div_euclid(duration);
    let mut run = 1i64;
    for &t in &ticks[1..] {
        let b = t.div_euclid(duration);
        if b == prev_bucket {
            run += 1;
        } else {
            counts.push(run);
            prev_bucket = b;
            run = 1;
        }
    }
    counts.push(run);
    counts
}

fn split_oversized_counts(counts: Vec<i64>, max_len: i64) -> Vec<i64> {
    if counts.iter().all(|&c| c <= max_len) {
        return counts;
    }
    let mut out = Vec::with_capacity(counts.len());
    for mut c in counts {
        while c > max_len {
            out.push(max_len);
            c -= max_len;
        }
        if c > 0 {
            out.push(c);
        }
    }
    out
}

pub(crate) fn compute_block_sizes(ticks: &[i64], sizing: &BlockSizing) -> Vec<i64> {
    let n = ticks.len();
    if n == 0 {
        return Vec::new();
    }
    match sizing {
        BlockSizing::Fixed(block_len) => {
            let bl = *block_len;
            let mut out = Vec::with_capacity(n.div_ceil(bl));
            let mut rem = n;
            while rem > bl {
                out.push(bl as i64);
                rem -= bl;
            }
            out.push(rem as i64);
            out
        }
        BlockSizing::Time {
            preferred_size,
            preferred_durations,
            max_block_len,
        } => {
            let max_len = *max_block_len as i64;
            let target = *preferred_size as f64;
            let mut best_score = f64::INFINITY;
            let mut best_counts: Option<Vec<i64>> = None;
            for &dur in preferred_durations {
                let counts = bucket_counts_for_duration(ticks, dur);
                if counts.iter().copied().max().unwrap_or(0) > max_len {
                    continue;
                }
                let mut sorted = counts.clone();
                sorted.sort_unstable();
                let mid = sorted.len() / 2;
                let median = if sorted.len() % 2 == 1 {
                    sorted[mid] as f64
                } else {
                    0.5 * (sorted[mid - 1] as f64 + sorted[mid] as f64)
                };
                let score = (median / target).ln().abs();
                if score < best_score {
                    best_score = score;
                    best_counts = Some(counts);
                }
            }
            if let Some(counts) = best_counts {
                return counts;
            }
            let mut dur = preferred_durations[0];
            let mut counts = bucket_counts_for_duration(ticks, dur);
            while counts.iter().copied().max().unwrap_or(0) > max_len && dur >= 2 {
                dur /= 2;
                counts = bucket_counts_for_duration(ticks, dur);
            }
            split_oversized_counts(counts, max_len)
        }
    }
}

fn tick_in_ranges(t: i64, ranges: &[(i64, i64)]) -> bool {
    for &(r0, r1) in ranges {
        if t >= r0 && t < r1 {
            return true;
        }
    }
    false
}

fn interval_overlaps_ranges(first_t: i64, last_t: i64, ranges: &[(i64, i64)]) -> bool {
    for &(r0, r1) in ranges {
        if r0 <= last_t && r1 > first_t {
            return true;
        }
    }
    false
}

struct EncodedSegment {
    body: Vec<u8>,
    layout: BodyLayout,
    block_flags: Vec<u8>,
    block_sizes: Vec<i64>,
    time_starts: Vec<i64>,
    escaped_values: Vec<f64>,
    escape_offsets: Vec<usize>,
}

enum UpsertPiece {
    Untouched(usize, usize),
    Encoded(usize),
}

/// The stored decisions an upsert offers each re-encoded block ([`BlockPrior`]), and each
/// sample's [`SampleOrigin`].
///
/// A new block gets its stored block's grid when all its kept samples come from that one block,
/// they are at least half of it, and it hasn't grown across a power of two since:
/// `floor(log2(new len)) <= floor(log2(stored len))`. Sample counts survive decoding exactly, so
/// these rules add no knife edge of their own; each held decision rests on at least half the
/// block's samples, and a block grown from 100 to 10,000 samples by upserts is re-decided at
/// 128, 256, ..., 8,192 (after a deletion, as soon as new samples outnumber the kept ones).
/// Blocks mixing stored blocks, or with only new samples, are decided afresh.
fn stored_priors(
    parsed: &ParsedGroup,
    sizes: &[i64],
    sources: &[Option<(usize, bool)>],
) -> (Vec<Option<BlockPrior>>, Vec<SampleOrigin>) {
    let num_stored = parsed.header.num_blocks;
    let flags = parsed.block_flags();
    let origins: Vec<SampleOrigin> = sources
        .iter()
        .map(|s| match s {
            None => SampleOrigin::New,
            Some((_, false)) => SampleOrigin::Kept,
            Some((_, true)) => SampleOrigin::KeptEscaped,
        })
        .collect();
    let mut priors = vec![None; sizes.len()];
    let mut first = 0usize;
    for (prior, &size) in priors.iter_mut().zip(sizes) {
        let len = usize::try_from(size).unwrap_or(0);
        let block = &sources[first..first + len];
        first += len;
        let mut origin = None;
        let mut kept = 0usize;
        let mut mixed = false;
        for &(stored, _) in block.iter().flatten() {
            kept += 1;
            match origin {
                None => origin = Some(stored),
                Some(o) if o != stored => mixed = true,
                _ => {}
            }
        }
        let (Some(stored), false) = (origin, mixed) else {
            continue;
        };
        let stored_len = parsed.block_sizes[stored] as usize;
        // Counts only: the stored decision must rest on at least half the block's samples (kept
        // ones), and the block mustn't have grown across a power of two since it was stored.
        if 2 * kept < len || len.ilog2() > stored_len.max(1).ilog2() {
            continue;
        }
        let grid_kind = flags[stored] & (BLOCK_FLAG_DECIMAL | BLOCK_FLAG_SCALED);
        *prior = Some(BlockPrior {
            grid_kind,
            grid_exp: get_int16(
                &parsed.body,
                grid_exponents_start(num_stored),
                num_stored,
                stored,
            ),
            grid_scale: if grid_kind & BLOCK_FLAG_SCALED != 0 {
                i64::from(get_uint32(
                    &parsed.body,
                    grid_scales_start(num_stored),
                    num_stored,
                    stored,
                ))
            } else {
                0
            },
        });
    }
    (priors, origins)
}

/// Single-pass timestamp-keyed upsert and range deletion for a timed single-series (or untagged)
/// block group.
///
/// Decompresses once, decodes only touched blocks, carries untouched blocks over verbatim via
/// `copy_block_ranges` without re-quantizing, and returns `UpdatedGroup` with per-block summary
/// statistics for the newly encoded blocks. Re-encoded blocks hold their stored decisions where
/// [`stored_priors`] offers them (ENCODER.md §6).
#[allow(clippy::too_many_arguments)]
pub fn upsert_group(
    payload: &[u8],
    samples: &[f64],
    ticks: &[i64],
    delete_ranges: &[(i64, i64)],
    start_time: Option<i64>,
    end_time: Option<i64>,
    sizing: &BlockSizing,
    params: &EncodeParams,
    residual_layout: ResidualLayout,
    flush: bool,
    zstd_levels: &[i32],
) -> Result<UpdatedGroup, DecodeError> {
    let err = DecodeError::InvalidFormat;
    let parsed = decompress_body(payload)?;
    if !parsed.has_time() {
        return Err(err(
            "the block group has no time axis: use update".to_string()
        ));
    }
    if parsed.series.as_ref().is_some_and(|t| t.tags.len() > 1) {
        return Err(err(
            "cannot upsert into a group of several series; call split_tagged first".to_string(),
        ));
    }
    if samples.len() != ticks.len() {
        return Err(err(format!(
            "times must have one entry per sample ({}), got {}",
            samples.len(),
            ticks.len()
        )));
    }
    if !ticks.is_empty() {
        for i in 1..ticks.len() {
            if ticks[i] < ticks[i - 1] {
                return Err(err(decrease_error_message(ticks, i)));
            }
        }
        if ticks[0] == INT64_MIN {
            return Err(err("times contain NaT".to_string()));
        }
    }
    if let (Some(st), Some(en)) = (start_time, end_time) {
        if en < st {
            return Err(err("end_time must be >= start_time".to_string()));
        }
    }
    if let Some(st) = start_time {
        if !ticks.is_empty() && ticks[0] < st {
            return Err(err(
                "all sample times must be at or after start_time".to_string()
            ));
        }
    }
    if let Some(en) = end_time {
        if !ticks.is_empty() && *ticks.last().unwrap() >= en {
            return Err(err(
                "all sample times must be strictly before end_time".to_string()
            ));
        }
    }
    if samples.is_empty() && delete_ranges.is_empty() {
        return Ok(UpdatedGroup {
            payload: payload.to_vec(),
            indices: Vec::new(),
            block_min: Vec::new(),
            block_max: Vec::new(),
            block_mean: Vec::new(),
            block_start_times: Some(Vec::new()),
        });
    }

    let num_blocks = parsed.block_sizes.len();
    let TimeMetadata {
        starts,
        steps,
        refs,
    } = read_parsed_time_metadata(&parsed)?;
    let block_flags = parsed.block_flags();

    // Compute upper-bound end time for each non-empty block using the next non-empty block's
    // start, so we only decode irregular block tails for blocks that could possibly intersect.
    let mut next_start = vec![i64::MAX; num_blocks];
    let mut following_start = i64::MAX;
    for b in (0..num_blocks).rev() {
        next_start[b] = following_start;
        if parsed.block_sizes[b] > 0 {
            following_start = starts[b];
        }
    }

    let mut b_start = vec![0i64; num_blocks];
    let mut b_end = vec![0i64; num_blocks];
    let mut candidate_irreg = Vec::new();

    for b in 0..num_blocks {
        let sz = parsed.block_sizes[b];
        if sz == 0 {
            continue;
        }
        let first_t = starts[b];
        b_start[b] = first_t;
        if (block_flags[b] & BLOCK_FLAG_IRREGULAR_TIME) == 0 {
            b_end[b] = regular_last_tick(b, first_t, steps[b], refs[b], sz)?;
        } else {
            let upper = next_start[b];
            let might_overlap = interval_overlaps_ranges(first_t, upper, delete_ranges)
                || (!ticks.is_empty()
                    && ticks.partition_point(|&t| t < first_t)
                        < ticks.partition_point(|&t| t <= upper));
            if might_overlap {
                candidate_irreg.push(b);
            } else {
                // Guaranteed untouched: b_end won't be needed for overlap checks.
                b_end[b] = upper;
            }
        }
    }

    if !candidate_irreg.is_empty() {
        let mut tc = read_parsed_time_columns(&parsed, &candidate_irreg)?;
        let tails = last_ticks(&parsed, &mut tc, &candidate_irreg)?;
        for (b, tail) in candidate_irreg.into_iter().zip(tails) {
            b_end[b] = tail;
        }
    }

    // Mark touched blocks.
    let mut touched = vec![false; num_blocks];
    let mut touched_ids = Vec::new();
    for b in 0..num_blocks {
        if parsed.block_sizes[b] == 0 {
            continue;
        }
        let first_t = b_start[b];
        let last_t = b_end[b];
        let hit_range = interval_overlaps_ranges(first_t, last_t, delete_ranges);
        let hit_tick = !ticks.is_empty()
            && ticks.partition_point(|&t| t < first_t) < ticks.partition_point(|&t| t <= last_t);
        if hit_range || hit_tick {
            touched[b] = true;
            touched_ids.push(b);
        }
    }

    if touched_ids.is_empty() && ticks.is_empty() {
        return Ok(UpdatedGroup {
            payload: payload.to_vec(),
            indices: Vec::new(),
            block_min: Vec::new(),
            block_max: Vec::new(),
            block_mean: Vec::new(),
            block_start_times: Some(Vec::new()),
        });
    }

    // Selectively decode ONLY touched blocks (values + times).
    let (decoded_vals, decoded_ticks) = if touched_ids.is_empty() {
        (Vec::new(), Vec::new())
    } else {
        let mut all_vals = vec![0.0f64; parsed.header.num_samples];
        decode_blocks(
            &parsed.body,
            &parsed.layout,
            &touched_ids,
            &mut all_vals,
            parsed.header.byte_planes,
            parsed.series.as_ref(),
            true,
            &parsed.escaped_values,
            &parsed.escape_offsets,
        );
        let mut tc = read_parsed_time_columns(&parsed, &touched_ids)?;
        let all_ticks = expand_parsed_times(&parsed, &mut tc, &touched_ids)?;
        (all_vals, all_ticks)
    };
    // Which kept samples their stored blocks escaped, so re-encoding can hold the escapes.
    let mut stored_escapes = vec![
        false;
        if touched_ids.is_empty() {
            0
        } else {
            parsed.header.num_samples
        }
    ];
    for &b in &touched_ids {
        let range = parsed.layout.sample_offsets[b]..parsed.layout.sample_offsets[b + 1];
        stored_escaped_samples(
            &parsed.body,
            &parsed.layout,
            true,
            b,
            &mut stored_escapes[range],
        );
    }

    let mut pieces: Vec<UpsertPiece> = Vec::new();
    let mut encoded_segments: Vec<EncodedSegment> = Vec::new();
    let mut out_indices: Vec<i64> = Vec::new();
    let mut out_min: Vec<f64> = Vec::new();
    let mut out_max: Vec<f64> = Vec::new();
    let mut out_mean: Vec<f64> = Vec::new();
    let mut out_start_times: Vec<i64> = Vec::new();
    let mut out_block_cursor = 0usize;

    let mut dirty_vals: Vec<f64> = Vec::new();
    let mut dirty_ticks: Vec<i64> = Vec::new();
    // Per dirty sample: `(stored block, escaped there)` for kept samples, `None` for new ones.
    let mut dirty_src: Vec<Option<(usize, bool)>> = Vec::new();
    let mut new_pos = 0usize;
    let n_new = ticks.len();

    let flush_dirty = |up_to_pos: usize,
                       new_pos: &mut usize,
                       dirty_vals: &mut Vec<f64>,
                       dirty_ticks: &mut Vec<i64>,
                       dirty_src: &mut Vec<Option<(usize, bool)>>,
                       pieces: &mut Vec<UpsertPiece>,
                       encoded_segments: &mut Vec<EncodedSegment>,
                       out_block_cursor: &mut usize,
                       out_indices: &mut Vec<i64>,
                       out_min: &mut Vec<f64>,
                       out_max: &mut Vec<f64>,
                       out_mean: &mut Vec<f64>,
                       out_start_times: &mut Vec<i64>|
     -> Result<(), DecodeError> {
        if up_to_pos > *new_pos {
            dirty_vals.extend_from_slice(&samples[*new_pos..up_to_pos]);
            dirty_ticks.extend_from_slice(&ticks[*new_pos..up_to_pos]);
            dirty_src.resize(dirty_vals.len(), None);
            *new_pos = up_to_pos;
        }
        if dirty_ticks.is_empty() {
            return Ok(());
        }
        // Stable sort by timestamp (preserves relative order of duplicate timestamps).
        let mut order: Vec<usize> = (0..dirty_ticks.len()).collect();
        order.sort_by_key(|&i| dirty_ticks[i]);
        let sorted_vals: Vec<f64> = order.iter().map(|&i| dirty_vals[i]).collect();
        let sorted_ticks: Vec<i64> = order.iter().map(|&i| dirty_ticks[i]).collect();
        let sorted_src: Vec<Option<(usize, bool)>> = order.iter().map(|&i| dirty_src[i]).collect();
        dirty_vals.clear();
        dirty_ticks.clear();
        dirty_src.clear();

        let sizes = compute_block_sizes(&sorted_ticks, sizing);
        let (block_priors, origins) = stored_priors(&parsed, &sizes, &sorted_src);
        let priors = Priors {
            blocks: &block_priors,
            origins: &origins,
        };
        let (vcols, tcols_opt) =
            encode_columns_holding(&sorted_vals, &sizes, params, Some(&sorted_ticks), priors)
                .map_err(err)?;
        let tcols = tcols_opt.expect("timed upsert produces time columns");
        let seg_layout = compute_body_layout(&vcols.block_flags, &vcols.block_sizes);
        let seg_body = write_body(&vcols, Some(&tcols), &seg_layout).map_err(err)?;

        // Compute per-block escape_offsets for the freshly encoded segment.
        let mut escape_offsets = Vec::with_capacity(vcols.block_sizes.len() + 1);
        escape_offsets.push(0usize);
        let mut esc_cursor = 0usize;
        let mut sample_cursor = 0usize;
        for (&flags, &sz) in vcols.block_flags.iter().zip(vcols.block_sizes.iter()) {
            let bl = sz as usize;
            if (flags & crate::format::BLOCK_FLAG_SAMPLE_CODES) != 0 {
                for &code in &vcols.sample_codes[sample_cursor..sample_cursor + bl] {
                    if code == crate::format::CODE_ESCAPE {
                        esc_cursor += 1;
                    }
                }
            }
            escape_offsets.push(esc_cursor);
            sample_cursor += bl;
        }

        for local_b in 0..vcols.block_sizes.len() {
            out_indices.push((*out_block_cursor + local_b) as i64);
            out_min.push(vcols.stats.block_min[local_b]);
            out_max.push(vcols.stats.block_max[local_b]);
            out_mean.push(vcols.stats.block_mean[local_b]);
            out_start_times.push(if vcols.block_sizes[local_b] > 0 {
                tcols.starts[local_b]
            } else {
                INT64_MIN
            });
        }
        *out_block_cursor += vcols.block_sizes.len();

        let seg_idx = encoded_segments.len();
        encoded_segments.push(EncodedSegment {
            body: seg_body,
            layout: seg_layout,
            block_flags: vcols.block_flags,
            block_sizes: vcols.block_sizes,
            time_starts: tcols.starts,
            escaped_values: vcols.escaped_values,
            escape_offsets,
        });
        pieces.push(UpsertPiece::Encoded(seg_idx));
        Ok(())
    };

    let mut b = 0usize;
    while b < num_blocks {
        if touched[b] {
            let s0 = parsed.layout.sample_offsets[b];
            let s1 = parsed.layout.sample_offsets[b + 1];
            for idx in s0..s1 {
                let t = decoded_ticks[idx];
                if tick_in_ranges(t, delete_ranges) {
                    continue;
                }
                if !ticks.is_empty() && ticks.binary_search(&t).is_ok() {
                    continue;
                }
                dirty_vals.push(decoded_vals[idx]);
                dirty_ticks.push(t);
                dirty_src.push(Some((b, stored_escapes[idx])));
            }
            if n_new > 0 && parsed.block_sizes[b] > 0 {
                let hi = ticks.partition_point(|&t| t <= b_end[b]);
                if hi > new_pos {
                    dirty_vals.extend_from_slice(&samples[new_pos..hi]);
                    dirty_ticks.extend_from_slice(&ticks[new_pos..hi]);
                    dirty_src.resize(dirty_vals.len(), None);
                    new_pos = hi;
                }
            }
            b += 1;
            continue;
        }

        // Untouched block b: flush any dirty data (and any new samples strictly before b).
        let before_pos = if parsed.block_sizes[b] > 0 && n_new > 0 {
            ticks.partition_point(|&t| t < b_start[b])
        } else {
            new_pos
        };
        flush_dirty(
            before_pos,
            &mut new_pos,
            &mut dirty_vals,
            &mut dirty_ticks,
            &mut dirty_src,
            &mut pieces,
            &mut encoded_segments,
            &mut out_block_cursor,
            &mut out_indices,
            &mut out_min,
            &mut out_max,
            &mut out_mean,
            &mut out_start_times,
        )?;

        let mut run_end = b + 1;
        while run_end < num_blocks && !touched[run_end] {
            if parsed.block_sizes[run_end] > 0
                && new_pos < n_new
                && ticks[new_pos] < b_start[run_end]
            {
                break;
            }
            run_end += 1;
        }
        pieces.push(UpsertPiece::Untouched(b, run_end));
        out_block_cursor += run_end - b;
        b = run_end;
    }

    // Flush any remaining dirty data and trailing new samples.
    flush_dirty(
        n_new,
        &mut new_pos,
        &mut dirty_vals,
        &mut dirty_ticks,
        &mut dirty_src,
        &mut pieces,
        &mut encoded_segments,
        &mut out_block_cursor,
        &mut out_indices,
        &mut out_min,
        &mut out_max,
        &mut out_mean,
        &mut out_start_times,
    )?;

    // Assemble the final body in ONE copy_block_ranges + ONE pack_body pass.
    let body_cow = normalized_byte_plane_body(&parsed);
    let mut slices = Vec::with_capacity(pieces.len());
    let mut total_blocks = 0usize;
    let mut total_samples = 0usize;
    for piece in &pieces {
        match *piece {
            UpsertPiece::Untouched(b0, b1) => {
                total_blocks = total_blocks.saturating_add(b1 - b0);
                for &sz in &parsed.block_sizes[b0..b1] {
                    total_samples = total_samples.saturating_add(sz as usize);
                }
                slices.push(BlockSlice {
                    body: &body_cow,
                    layout: &parsed.layout,
                    block_flags,
                    block_sizes: &parsed.block_sizes,
                    time_starts: Some(&starts),
                    escaped_values: &parsed.escaped_values,
                    escape_offsets: &parsed.escape_offsets,
                    start_block: b0,
                    end_block: b1,
                });
            }
            UpsertPiece::Encoded(seg_idx) => {
                let seg = &encoded_segments[seg_idx];
                total_blocks = total_blocks.saturating_add(seg.block_sizes.len());
                for &sz in &seg.block_sizes {
                    total_samples = total_samples.saturating_add(sz as usize);
                }
                slices.push(BlockSlice {
                    body: &seg.body,
                    layout: &seg.layout,
                    block_flags: &seg.block_flags,
                    block_sizes: &seg.block_sizes,
                    time_starts: Some(&seg.time_starts),
                    escaped_values: &seg.escaped_values,
                    escape_offsets: &seg.escape_offsets,
                    start_block: 0,
                    end_block: seg.block_sizes.len(),
                });
            }
        }
    }
    check_group_counts(total_blocks, total_samples, None).map_err(err)?;

    let (out_body, out_layout) = copy_block_ranges(&slices, true);
    let series_table = parsed
        .series
        .as_ref()
        .map(|t| SeriesTable::new(t.tags.clone(), vec![total_blocks]));
    let out_payload = pack_body(
        out_body,
        &out_layout,
        total_blocks,
        total_samples,
        parsed.header.time_unit,
        residual_layout,
        flush,
        zstd_levels,
        series_table.as_ref(),
    )
    .map_err(err)?;

    Ok(UpdatedGroup {
        payload: out_payload,
        indices: out_indices,
        block_min: out_min,
        block_max: out_max,
        block_mean: out_mean,
        block_start_times: Some(out_start_times),
    })
}
