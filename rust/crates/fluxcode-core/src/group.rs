// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Garry Boyer
//! Block-group orchestration: unified untimed/timed encoding and binary splicing updates.
//!
//! Mirrors `fluxcode/_group.py` with 100% behavioral and bit-for-bit parity. Handles:
//! - Unified encoding of untimed and timed block groups (including optional `time_error`
//!   rounding and `group_time_step` scaling).
//! - Binary splicing of replacement/appended blocks into an existing compressed block group
//!   while copying untouched blocks verbatim at the byte level.

use crate::bitpacking::{to_byte_planes, write_escaped_values};
use crate::body::{pack_body, splice_body, write_body, EncodedTimeColumns};
use crate::compress::ResidualLayout;
use crate::decoder::{decompress_body, DecodeError, ParsedGroup};
use crate::encoder::{
    encode_untimed_group, encode_value_columns, EncodeParams, EncodedValueColumns,
};
use crate::escapes::splice_escaped_values;
use crate::format::{
    compute_body_layout, BLOCK_FLAG_IRREGULAR_TIME, BYTES_PER_ESCAPED_VALUE, MAX_BLOCKS,
    MAX_BLOCK_LEN, MAX_GROUP_SAMPLES,
};
use crate::time::{
    encode_times, expand_times, read_time_columns, read_time_residuals, TimeEncodeError, INT64_MIN,
};
use crate::time_rounding::{decrease_error_message, snap_ticks, TIME_ERROR_SLACK};

/// Result of encoding a block group (untimed or timed).
#[derive(Debug, Clone)]
pub struct EncodedGroup {
    /// Complete compressed block group bytes (8-byte header + zstd frame).
    pub payload: Vec<u8>,
    /// Per-block minimum finite sample (`NaN` if empty or all non-finite).
    pub block_min: Vec<f64>,
    /// Per-block maximum finite sample (`NaN` if empty or all non-finite).
    pub block_max: Vec<f64>,
    /// Per-block mean finite sample (`NaN` if empty or all non-finite).
    pub block_mean: Vec<f64>,
    /// Per-block start timestamp ticks (`INT64_MIN` for empty blocks), or `None` when untimed.
    pub block_start_times: Option<Vec<i64>>,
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
    let num_blocks = block_sizes.len();
    let mut time_flags = vec![0u8; num_blocks];
    let time_columns = if let Some(t) = ticks {
        let offsets = sample_offsets(block_sizes);
        Some(encode_time_columns(t, &offsets, &mut time_flags)?)
    } else {
        None
    };
    let encoded = encode_value_columns(
        samples,
        block_sizes,
        ticks.unwrap_or(&[]),
        if ticks.is_some() { &time_flags } else { &[] },
        params,
    )?;
    Ok((encoded, time_columns))
}

/// Encodes and compresses a block group (untimed or timed) in a single pure-Rust pass.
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
) -> Result<EncodedGroup, DecodeError> {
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
    )
    .map_err(DecodeError::InvalidFormat)?;

    let start_times = block_start_times(tc, block_sizes);
    Ok(EncodedGroup {
        payload,
        block_min: encoded.stats.block_min,
        block_max: encoded.stats.block_max,
        block_mean: encoded.stats.block_mean,
        block_start_times: Some(start_times),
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

    let has_time = parsed.has_time();
    let converted_old_body;
    let old_body_slice: &[u8] = if parsed.header.byte_planes {
        &parsed.body
    } else {
        converted_old_body = to_byte_planes(
            &parsed.body,
            num_old_blocks,
            parsed.layout.total_plane_bytes(),
            has_time,
        );
        &converted_old_body
    };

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

    let payload = pack_body(
        body,
        &layout,
        num_blocks,
        num_samples,
        parsed.header.time_unit,
        residual_layout,
        flush,
        zstd_levels,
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
