// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Garry Boyer
//! Fixed-duration time-partitioned block groups: encoding, point updates, and block replacement.
//!
//! Block `b` holds samples timed in `[start_time + b * block_duration, start_time + (b + 1) *
//! block_duration)`. `start_time` and `block_duration` are supplied by the caller (not stored in
//! the group header).
//!
//! When `time_error > 0`, each block's timestamps are rounded within `[block_start, block_end]`
//! (inclusive of `block_end` so a tick near the upper edge can snap onto the next block's start
//! without leaving its block). Because [`update_time_blocks`] operates by timestamp, it also
//! inspects any preceding block that may hold a tick rounded up to its upper boundary.

use crate::body::EncodedTimeColumns;
use crate::compress::ResidualLayout;
use crate::decoder::{decode_blocks, decompress_body, DecodeError, ParsedGroup};
use crate::encoder::EncodeParams;
use crate::format::{MAX_BLOCKS, MAX_BLOCK_LEN};
use crate::group::{
    empty_update, encode_group, encode_tagged_group, expand_parsed_times, read_parsed_time_columns,
    sample_offsets, splice_group, stored_seeds, stored_tails, EncodedGroup, SeriesOrder,
    TaggedSeries, UpdatedGroup,
};
use crate::time::INT64_MAX;
use crate::time_rounding::{decrease_error_message, snap_ticks};

#[cfg(test)]
thread_local! {
    /// Block indices decoded by `decode_blocks` during the most recent `update_time_blocks` call.
    static LAST_DECODED_BLOCKS: std::cell::RefCell<Vec<usize>> =
        const { std::cell::RefCell::new(Vec::new()) };
}

/// Maps each timestamp tick to its fixed-duration block index `(tick - start) / duration`.
pub fn assign_time_blocks(ticks: &[i64], start: i64, duration: i64) -> Result<Vec<usize>, String> {
    if duration <= 0 {
        return Err(format!(
            "block_duration must be positive, got {duration} ticks"
        ));
    }
    if let Some(&min_tick) = ticks.iter().min() {
        if min_tick < start {
            return Err(format!(
                "times must be at or after start_time: got {min_tick} before {start}"
            ));
        }
    }
    let dur_u = duration as u64;
    let start_u = start as u64;
    let mut ids = Vec::with_capacity(ticks.len());
    let mut max_id = 0u64;
    for &tick in ticks {
        let id = (tick as u64).wrapping_sub(start_u) / dur_u;
        max_id = max_id.max(id);
        ids.push(id as usize);
    }
    if !ticks.is_empty() && max_id >= MAX_BLOCKS as u64 {
        return Err(format!(
            "times reach block {max_id}, past the last block a block group holds ({})",
            MAX_BLOCKS - 1
        ));
    }
    Ok(ids)
}

/// Computes per-block sample counts from block 0 through the last non-empty time block.
pub fn time_block_sizes(ticks: &[i64], start: i64, duration: i64) -> Result<Vec<i64>, String> {
    let ids = assign_time_blocks(ticks, start, duration)?;
    if ids.is_empty() {
        return Ok(Vec::new());
    }
    let num_blocks = ids[ids.len() - 1] + 1;
    let mut sizes = vec![0i64; num_blocks];
    for id in ids {
        sizes[id] += 1;
    }
    Ok(sizes)
}

/// Computes inclusive `[low, high]` timestamp rounding bounds for each block in `indices`, with
/// `high` capped at `INT64_MAX`.
pub fn block_bounds(indices: &[usize], start: i64, duration: i64) -> (Vec<i64>, Vec<i64>) {
    let start_128 = i128::from(start);
    let dur_128 = i128::from(duration);
    let max_128 = i128::from(INT64_MAX);
    let mut lows = Vec::with_capacity(indices.len());
    let mut highs = Vec::with_capacity(indices.len());
    for &idx in indices {
        let lo = start_128 + i128::from(idx as u64) * dur_128;
        let hi = (lo + dur_128).min(max_128);
        lows.push(lo as i64);
        highs.push(hi as i64);
    }
    (lows, highs)
}

/// Encodes a timed series into fixed-duration blocks within a single block group.
#[allow(clippy::too_many_arguments)]
pub fn encode_time_blocks(
    samples: &[f64],
    ticks: &[i64],
    start_time: i64,
    block_duration: i64,
    time_unit: u8,
    time_error: f64,
    params: &EncodeParams,
    residual_layout: ResidualLayout,
    flush: bool,
    zstd_levels: &[i32],
    tag: Option<&str>,
) -> Result<EncodedGroup, DecodeError> {
    if ticks.len() != samples.len() {
        return Err(DecodeError::InvalidFormat(format!(
            "times must be 1-D with one entry per sample ({}), got length {}",
            samples.len(),
            ticks.len()
        )));
    }
    let sizes =
        time_block_sizes(ticks, start_time, block_duration).map_err(DecodeError::InvalidFormat)?;
    let snapped_storage;
    let effective_ticks: &[i64] = if time_error > 0.0 {
        let indices: Vec<usize> = (0..sizes.len()).collect();
        let (lows, highs) = block_bounds(&indices, start_time, block_duration);
        let offsets = sample_offsets(&sizes);
        let (rounded, _) = snap_ticks(
            ticks,
            &offsets,
            time_error,
            None,
            None,
            Some((&lows, &highs)),
        )
        .map_err(DecodeError::InvalidFormat)?;
        if let Some(v) = rounded {
            snapped_storage = v;
            &snapped_storage
        } else {
            ticks
        }
    } else {
        ticks
    };
    match tag {
        Some(tag) => encode_tagged_group(
            &[TaggedSeries {
                tag,
                samples,
                block_sizes: &sizes,
                ticks: Some(effective_ticks),
            }],
            time_unit,
            0.0,
            params,
            residual_layout,
            flush,
            zstd_levels,
            SeriesOrder::Input,
        )
        .map(|t| t.group),
        None => encode_group(
            samples,
            &sizes,
            Some(effective_ticks),
            time_unit,
            time_error,
            false,
            params,
            residual_layout,
            flush,
            zstd_levels,
        ),
    }
}

/// Computes boolean masks of existing blocks touched (overlapped) and fully covered by `ranges`.
fn block_masks(
    ranges: &[(i64, i64)],
    start: i64,
    duration: i64,
    num_blocks: usize,
) -> (Vec<bool>, Vec<bool>) {
    let mut touched = vec![false; num_blocks];
    let mut covered = vec![false; num_blocks];
    let start_128 = i128::from(start);
    let dur_128 = i128::from(duration);
    let num_128 = num_blocks as i128;

    for &(range_start, range_end) in ranges {
        if range_end <= start {
            continue;
        }
        let rs = i128::from(range_start);
        let re = i128::from(range_end);

        // touched: [max(range_start - start, 0) // duration, ceil((range_end - start) / duration))
        let t_lo = ((rs - start_128).max(0) / dur_128).min(num_128) as usize;
        let t_hi = ((re - start_128 + dur_128 - 1) / dur_128).min(num_128) as usize;
        for flag in &mut touched[t_lo..t_hi] {
            *flag = true;
        }

        // covered: [max(ceil((range_start - start) / duration), 0), (range_end - start) // duration)
        let c_lo = if rs <= start_128 {
            0usize
        } else {
            (((rs - start_128 + dur_128 - 1) / dur_128).min(num_128)) as usize
        };
        let c_hi = ((re - start_128) / dur_128).min(num_128) as usize;
        if c_lo < c_hi {
            for flag in &mut covered[c_lo..c_hi] {
                *flag = true;
            }
        }
    }
    (touched, covered)
}

/// Checks whether `tick` falls inside any sorted, disjoint `[start, end)` range.
#[inline(always)]
fn in_ranges(tick: i64, ranges: &[(i64, i64)]) -> bool {
    if ranges.is_empty() {
        return false;
    }
    let idx = ranges.partition_point(|&(s, _)| s <= tick);
    idx > 0 && tick < ranges[idx - 1].1
}

/// Finds stored blocks whose last tick sits at their exact upper boundary and is affected by the
/// update.
#[allow(clippy::too_many_arguments)]
fn blocks_with_end_tick(
    parsed: &ParsedGroup,
    time_columns: &mut EncodedTimeColumns,
    ticks: &[i64],
    new_ids: &[usize],
    ranges: &[(i64, i64)],
    start: i64,
    duration: i64,
    covered: &[bool],
) -> Result<Vec<usize>, DecodeError> {
    let num_blocks = parsed.header.num_blocks;
    let (lows, _) = block_bounds(new_ids, start, duration);
    let mut candidates = Vec::new();
    for ((&tick, &id), &low) in ticks.iter().zip(new_ids.iter()).zip(lows.iter()) {
        if tick == low && id > 0 && id - 1 < num_blocks {
            candidates.push(id - 1);
        }
    }
    let start_128 = i128::from(start);
    let dur_128 = i128::from(duration);
    for &(rs, re) in ranges {
        for edge in [rs, re] {
            if edge > start {
                let diff = i128::from(edge) - start_128;
                if diff % dur_128 == 0 {
                    let idx = (diff / dur_128 - 1) as usize;
                    if idx < num_blocks {
                        candidates.push(idx);
                    }
                }
            }
        }
    }
    candidates.sort_unstable();
    candidates.dedup();
    candidates.retain(|&b| parsed.block_sizes[b] > 0);
    if candidates.is_empty() {
        return Ok(Vec::new());
    }
    let (_, ends) = block_bounds(&candidates, start, duration);
    let mut reached_blocks = Vec::new();
    let mut reached_ends = Vec::new();
    for (b, end_tick) in candidates.into_iter().zip(ends) {
        let deleted = in_ranges(end_tick, ranges);
        let reached = if covered[b] {
            !deleted
        } else {
            deleted || ticks.binary_search(&end_tick).is_ok()
        };
        if reached {
            reached_blocks.push(b);
            reached_ends.push(end_tick);
        }
    }
    if reached_blocks.is_empty() {
        return Ok(Vec::new());
    }
    let (last_ticks, _) = stored_tails(parsed, time_columns, &reached_blocks)?;
    Ok(reached_blocks
        .into_iter()
        .zip(last_ticks)
        .zip(reached_ends)
        .filter_map(|((b, last), end_tick)| (last == end_tick).then_some(b))
        .collect())
}

/// Chronologically gathered `(ticks, values, block_ids)` from decoded stored blocks.
type GatheredSamples = (Vec<i64>, Vec<f64>, Vec<usize>);

/// Decodes the specified stored blocks into flat chronological `(ticks, values, block_ids)`
/// arrays.
fn gather_blocks(
    parsed: &ParsedGroup,
    decoded: &[usize],
    time_columns: &mut EncodedTimeColumns,
) -> Result<GatheredSamples, DecodeError> {
    if decoded.is_empty() {
        return Ok((Vec::new(), Vec::new(), Vec::new()));
    }
    #[cfg(test)]
    LAST_DECODED_BLOCKS.with(|cell| {
        cell.borrow_mut().extend_from_slice(decoded);
    });
    let mut all_values = vec![0.0f64; parsed.header.num_samples];
    decode_blocks(
        &parsed.body,
        &parsed.layout,
        decoded,
        &mut all_values,
        parsed.header.byte_planes,
        true,
        &parsed.escaped_values,
        &parsed.escape_offsets,
    );
    let all_ticks = expand_parsed_times(parsed, time_columns, decoded)?;

    let total: usize = decoded
        .iter()
        .map(|&b| parsed.block_sizes[b] as usize)
        .sum();
    let mut out_ticks = Vec::with_capacity(total);
    let mut out_values = Vec::with_capacity(total);
    let mut out_blocks = Vec::with_capacity(total);
    for &b in decoded {
        let first = parsed.layout.sample_offsets[b];
        let end = parsed.layout.sample_offsets[b + 1];
        out_ticks.extend_from_slice(&all_ticks[first..end]);
        out_values.extend_from_slice(&all_values[first..end]);
        out_blocks.resize(out_blocks.len() + (end - first), b);
    }
    Ok((out_ticks, out_values, out_blocks))
}

/// Merges surviving existing samples and incoming new samples in chronological order.
#[allow(clippy::too_many_arguments)]
fn merge_samples(
    old_ticks: &[i64],
    old_values: &[f64],
    old_blocks: &[usize],
    new_ticks: &[i64],
    new_values: &[f64],
    new_blocks: &[usize],
    ranges: &[(i64, i64)],
    changed: &mut [bool],
    sizes: &mut [i64],
) -> (Vec<i64>, Vec<f64>) {
    let num_old = old_ticks.len();
    let num_new = new_ticks.len();
    let num_ranges = ranges.len();

    let mut keep = vec![false; num_old];
    let mut range_idx = 0usize;
    let mut new_idx = 0usize;
    for old_idx in 0..num_old {
        let tick = old_ticks[old_idx];
        while new_idx < num_new && new_ticks[new_idx] < tick {
            new_idx += 1;
        }
        while range_idx < num_ranges && ranges[range_idx].1 <= tick {
            range_idx += 1;
        }
        let gone = (new_idx < num_new && new_ticks[new_idx] == tick)
            || (range_idx < num_ranges && ranges[range_idx].0 <= tick);
        keep[old_idx] = !gone;
        if gone {
            changed[old_blocks[old_idx]] = true;
        }
    }
    for &b in new_blocks {
        changed[b] = true;
    }

    let mut out_ticks = Vec::with_capacity(num_old + num_new);
    let mut out_values = Vec::with_capacity(num_old + num_new);
    new_idx = 0;
    for old_idx in 0..=num_old {
        while new_idx < num_new && (old_idx == num_old || new_ticks[new_idx] < old_ticks[old_idx]) {
            out_ticks.push(new_ticks[new_idx]);
            out_values.push(new_values[new_idx]);
            sizes[new_blocks[new_idx]] += 1;
            new_idx += 1;
        }
        if old_idx < num_old && keep[old_idx] && changed[old_blocks[old_idx]] {
            out_ticks.push(old_ticks[old_idx]);
            out_values.push(old_values[old_idx]);
            sizes[old_blocks[old_idx]] += 1;
        }
    }
    (out_ticks, out_values)
}

/// Applies timestamp-keyed upserts and range deletions to a time-partitioned block group.
#[allow(clippy::too_many_arguments)]
pub fn update_time_blocks(
    payload: &[u8],
    samples: &[f64],
    ticks: &[i64],
    start_time: i64,
    block_duration: i64,
    delete_ranges: &[(i64, i64)],
    time_error: f64,
    params: &EncodeParams,
    residual_layout: ResidualLayout,
    flush: bool,
    zstd_levels: &[i32],
) -> Result<UpdatedGroup, DecodeError> {
    #[cfg(test)]
    LAST_DECODED_BLOCKS.with(|cell| cell.borrow_mut().clear());

    let parsed = decompress_body(payload)?;
    if parsed.header.num_series > 1 {
        return Err(DecodeError::InvalidFormat(
            "updating a block group of several series is not supported yet".to_string(),
        ));
    }
    if !parsed.has_time() {
        return Err(DecodeError::InvalidFormat(
            "the block group has no time axis: use update".to_string(),
        ));
    }
    if ticks.len() != samples.len() {
        return Err(DecodeError::InvalidFormat(format!(
            "times must be 1-D with one entry per sample ({}), got length {}",
            samples.len(),
            ticks.len()
        )));
    }
    if time_error > 0.0 && !ticks.is_empty() {
        return Err(DecodeError::InvalidFormat(
            "update_time_blocks stores new times exactly, so it takes no time_error: replace_time_blocks re-encodes whole blocks with one"
                .to_string(),
        ));
    }
    let new_ids = assign_time_blocks(ticks, start_time, block_duration)
        .map_err(DecodeError::InvalidFormat)?;
    for idx in 1..ticks.len() {
        if ticks[idx] < ticks[idx - 1] {
            return Err(DecodeError::InvalidFormat(decrease_error_message(
                ticks, idx,
            )));
        }
    }

    let num_old_blocks = parsed.header.num_blocks;
    let (mut touched, mut covered) =
        block_masks(delete_ranges, start_time, block_duration, num_old_blocks);
    let mut time_columns = read_parsed_time_columns(&parsed, &[])?;

    let ends = blocks_with_end_tick(
        &parsed,
        &mut time_columns,
        ticks,
        &new_ids,
        delete_ranges,
        start_time,
        block_duration,
        &covered,
    )?;
    for b in ends {
        touched[b] = true;
        covered[b] = false;
    }
    let mut new_mask = vec![false; num_old_blocks];
    for &id in &new_ids {
        if id < num_old_blocks {
            new_mask[id] = true;
        }
    }
    let decoded: Vec<usize> = (0..num_old_blocks)
        .filter(|&b| !covered[b] && (touched[b] || new_mask[b]))
        .collect();

    let (gathered_ticks, gathered_values, gathered_blocks) =
        gather_blocks(&parsed, &decoded, &mut time_columns)?;

    let num_blocks = num_old_blocks.max(new_ids.last().map_or(0, |&last| last + 1));
    let mut changed = vec![false; num_blocks];
    let mut sizes = vec![0i64; num_blocks];
    let (merged_ticks, merged_values) = merge_samples(
        &gathered_ticks,
        &gathered_values,
        &gathered_blocks,
        ticks,
        samples,
        &new_ids,
        delete_ranges,
        &mut changed,
        &mut sizes,
    );

    for (b, &cov) in covered.iter().enumerate() {
        if cov && parsed.block_sizes[b] > 0 {
            changed[b] = true;
        }
    }

    let indices: Vec<usize> = changed
        .iter()
        .enumerate()
        .filter_map(|(b, &ch)| ch.then_some(b))
        .collect();
    if indices.is_empty() {
        return Ok(empty_update(payload, &parsed));
    }
    let changed_sizes: Vec<i64> = indices.iter().map(|&b| sizes[b]).collect();
    if let Some(&max_sz) = changed_sizes.iter().max() {
        if max_sz as usize > MAX_BLOCK_LEN {
            return Err(DecodeError::InvalidFormat(format!(
                "a block would hold over {MAX_BLOCK_LEN} samples"
            )));
        }
    }

    splice_group(
        &parsed,
        &indices,
        &merged_values,
        &changed_sizes,
        Some(&merged_ticks),
        time_error,
        false,
        params,
        residual_layout,
        flush,
        zstd_levels,
        Some(time_columns),
    )
}

/// Replaces whole declared blocks of a time-partitioned block group from source samples.
#[allow(clippy::too_many_arguments)]
pub fn replace_time_blocks(
    payload: &[u8],
    indices: &[i64],
    samples: &[f64],
    ticks: &[i64],
    start_time: i64,
    block_duration: i64,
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
    if !parsed.has_time() {
        return Err(DecodeError::InvalidFormat(
            "the block group has no time axis: use update".to_string(),
        ));
    }
    if ticks.len() != samples.len() {
        return Err(DecodeError::InvalidFormat(format!(
            "times must be 1-D with one entry per sample ({}), got length {}",
            samples.len(),
            ticks.len()
        )));
    }
    let mut usize_indices = Vec::with_capacity(indices.len());
    for (pos, &idx) in indices.iter().enumerate() {
        if idx < 0 || idx as usize >= MAX_BLOCKS {
            return Err(DecodeError::InvalidFormat(format!(
                "blocks must be integers from 0 to {}",
                MAX_BLOCKS - 1
            )));
        }
        if pos > 0 && idx <= indices[pos - 1] {
            return Err(DecodeError::InvalidFormat(
                "blocks must be strictly increasing".to_string(),
            ));
        }
        usize_indices.push(idx as usize);
    }

    let ids = assign_time_blocks(ticks, start_time, block_duration)
        .map_err(DecodeError::InvalidFormat)?;
    for idx in 1..ticks.len() {
        if ticks[idx] < ticks[idx - 1] {
            return Err(DecodeError::InvalidFormat(decrease_error_message(
                ticks, idx,
            )));
        }
    }

    let mut sizes = vec![0i64; usize_indices.len()];
    for (sample_idx, &id) in ids.iter().enumerate() {
        match usize_indices.binary_search(&id) {
            Ok(pos) => sizes[pos] += 1,
            Err(_) => {
                return Err(DecodeError::InvalidFormat(format!(
                    "sample {sample_idx} is timed in block {id}, which blocks doesn't declare"
                )));
            }
        }
    }

    if usize_indices.is_empty() {
        return Ok(empty_update(payload, &parsed));
    }
    if let Some(&max_sz) = sizes.iter().max() {
        if max_sz as usize > MAX_BLOCK_LEN {
            return Err(DecodeError::InvalidFormat(format!(
                "a block would hold over {MAX_BLOCK_LEN} samples"
            )));
        }
    }

    let mut time_columns = read_parsed_time_columns(&parsed, &[])?;
    let snapped_storage;
    let effective_ticks: &[i64] = if time_error > 0.0 && !ticks.is_empty() {
        let num_blocks = parsed
            .header
            .num_blocks
            .max(usize_indices[usize_indices.len() - 1] + 1);
        let mut spliced_sizes = vec![0i64; num_blocks];
        spliced_sizes[..parsed.header.num_blocks].copy_from_slice(&parsed.block_sizes);
        for (&idx, &sz) in usize_indices.iter().zip(sizes.iter()) {
            spliced_sizes[idx] = sz;
        }
        let (_, seed_ticks, seed_steps) =
            stored_seeds(&parsed, &mut time_columns, &spliced_sizes, &usize_indices)?;
        let (lows, highs) = block_bounds(&usize_indices, start_time, block_duration);
        let offsets = sample_offsets(&sizes);
        let (rounded, _) = snap_ticks(
            ticks,
            &offsets,
            time_error,
            Some(&seed_ticks),
            Some(&seed_steps),
            Some((&lows, &highs)),
        )
        .map_err(DecodeError::InvalidFormat)?;
        if let Some(v) = rounded {
            snapped_storage = v;
            &snapped_storage
        } else {
            ticks
        }
    } else {
        ticks
    };

    splice_group(
        &parsed,
        &usize_indices,
        samples,
        &sizes,
        Some(effective_ticks),
        time_error,
        false,
        params,
        residual_layout,
        flush,
        zstd_levels,
        Some(time_columns),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::decoder::decode_group;
    use crate::format::TimeUnitCode;
    use crate::grids::{GRIDS_RATIONAL, NO_FLOOR_EXP};

    fn default_params() -> EncodeParams {
        EncodeParams {
            min_bits: 1,
            max_bits: 16,
            orders_mask: 0x0F,
            noise_factor: 0.0,
            target_bits: 0.0,
            grids: GRIDS_RATIONAL,
            tolerance_exp: NO_FLOOR_EXP,
            tol_step: 0.0,
        }
    }

    fn last_decoded_blocks() -> Vec<usize> {
        LAST_DECODED_BLOCKS.with(|cell| cell.borrow().clone())
    }

    #[test]
    fn update_time_blocks_decodes_only_touched_blocks() {
        let start = 1_000_000i64;
        let duration = 1_000i64;
        // 6 blocks, 20 samples per block at 50-tick spacing.
        let mut ticks = Vec::new();
        let mut samples = Vec::new();
        for b in 0..6i64 {
            for i in 0..20i64 {
                ticks.push(start + b * duration + i * 50);
                samples.push((b * 100 + i) as f64);
            }
        }
        let params = default_params();
        let enc = encode_time_blocks(
            &samples,
            &ticks,
            start,
            duration,
            TimeUnitCode::Milliseconds as u8,
            0.0,
            &params,
            ResidualLayout::Heuristic,
            true,
            &[3],
            None,
        )
        .expect("encode_time_blocks failed");

        // 1. Upsert into block 2 only -> only block 2 is decoded.
        let _ = update_time_blocks(
            &enc.payload,
            &[999.0, 1000.0],
            &[start + 2 * duration + 100, start + 2 * duration + 125],
            start,
            duration,
            &[],
            0.0,
            &params,
            ResidualLayout::Heuristic,
            true,
            &[3],
        )
        .expect("upsert failed");
        assert_eq!(last_decoded_blocks(), vec![2]);

        // 2. Partial delete in block 1 + full cover of blocks 3 and 4 + upsert in block 5:
        //    Blocks 3 and 4 are fully covered (replaced without decoding), block 0 and 2 are
        //    untouched, so ONLY blocks 1 and 5 should be decoded.
        let _ = update_time_blocks(
            &enc.payload,
            &[777.0],
            &[start + 5 * duration + 250],
            start,
            duration,
            &[
                (start + duration + 100, start + duration + 400),
                (start + 3 * duration, start + 5 * duration),
            ],
            0.0,
            &params,
            ResidualLayout::Heuristic,
            true,
            &[3],
        )
        .expect("delete+upsert failed");
        assert_eq!(last_decoded_blocks(), vec![1, 5]);

        // 3. Out-of-range delete (no-op) -> zero blocks decoded.
        let _ = update_time_blocks(
            &enc.payload,
            &[],
            &[],
            start,
            duration,
            &[(start + 20 * duration, start + 25 * duration)],
            0.0,
            &params,
            ResidualLayout::Heuristic,
            true,
            &[3],
        )
        .expect("noop failed");
        assert!(last_decoded_blocks().is_empty());

        // 4. Appending beyond existing blocks (block 8) -> zero existing blocks decoded.
        let _ = update_time_blocks(
            &enc.payload,
            &[42.0],
            &[start + 8 * duration + 10],
            start,
            duration,
            &[],
            0.0,
            &params,
            ResidualLayout::Heuristic,
            true,
            &[3],
        )
        .expect("append failed");
        assert!(last_decoded_blocks().is_empty());
    }

    #[test]
    fn update_time_blocks_boundary_end_tick_decodes_only_affected_blocks() {
        let start = 0i64;
        let duration = 1_000i64;
        // 5 blocks of 100-tick spacing; block 1's last sample is at 1999 (1 tick before 2000),
        // which snaps to its upper boundary 2000 when encoded with time_error = 0.05.
        let mut ticks = Vec::new();
        let mut samples = Vec::new();
        for b in 0..5i64 {
            for i in 0..10i64 {
                let mut t = start + b * duration + i * 100;
                if b == 1 && i == 9 {
                    t = start + 2 * duration - 1;
                }
                ticks.push(t);
                samples.push((b * 10 + i) as f64);
            }
        }
        let params = default_params();
        let enc = encode_time_blocks(
            &samples,
            &ticks,
            start,
            duration,
            TimeUnitCode::Milliseconds as u8,
            0.05,
            &params,
            ResidualLayout::Heuristic,
            true,
            &[3],
            None,
        )
        .expect("encode_time_blocks with time_error failed");

        // Confirm block 1's last stored tick really snapped onto the block 1 / block 2 boundary.
        let dec = decode_group(&enc.payload).expect("decode_group failed");
        let dec_times = dec.times.expect("missing times");
        let b1_end = dec.block_sizes[0] as usize + dec.block_sizes[1] as usize;
        assert_eq!(dec_times[b1_end - 1], start + 2 * duration);

        // Upserting at the exact boundary tick `start + 2 * duration` (block 2's lower edge)
        // must decode block 1 (end-tick owner) and block 2 (upsert target), and NO other blocks.
        let upd = update_time_blocks(
            &enc.payload,
            &[1234.5],
            &[start + 2 * duration],
            start,
            duration,
            &[],
            0.0,
            &params,
            ResidualLayout::Heuristic,
            true,
            &[3],
        )
        .expect("boundary upsert failed");
        assert_eq!(last_decoded_blocks(), vec![1, 2]);
        assert_eq!(upd.indices, vec![1, 2]);

        // Upserting at `start + 3 * duration` (block 3's lower edge), where block 2's last tick
        // is NOT on the boundary, must decode ONLY block 3 (not block 2).
        let _ = update_time_blocks(
            &enc.payload,
            &[5678.5],
            &[start + 3 * duration],
            start,
            duration,
            &[],
            0.0,
            &params,
            ResidualLayout::Heuristic,
            true,
            &[3],
        )
        .expect("non-boundary edge upsert failed");
        assert_eq!(last_decoded_blocks(), vec![3]);
    }
}
