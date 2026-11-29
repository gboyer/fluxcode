// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Garry Boyer
//! PyO3 extension module wrapping `fluxcode_core` without holding the GIL.
//!
//! All algorithmic work lives in `fluxcode_core` (pure Rust, zero Python dependencies). This
//! crate validates NumPy slices and Python arguments under the GIL, releases the GIL via
//! `Python::detach`, delegates to `fluxcode_core`, and converts results back into Python objects.

use fluxcode_core::compress::{self, ResidualLayout};
use fluxcode_core::decoder::{self, DecodeError};
use fluxcode_core::encoder::EncodeParams;
use fluxcode_core::group;
use fluxcode_core::planes;
use fluxcode_core::time_blocks;
use fluxcode_core::time_rounding;
use numpy::{PyArray1, PyReadonlyArray1};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyBytes;

/// Lockstep interface version checked by `fluxcode/_compress.py` (`RUST_INTERFACE_VERSION`).
///
/// `fluxcode` and `fluxcode_rs` are always developed and deployed in lockstep—no cross-version
/// ABI compatibility is intended. Bump this freely whenever the Python↔Rust boundary changes.
const INTERFACE_VERSION: u32 = 16;

/// Converts a `DecodeError` into a Python `ValueError` or `zstandard.ZstdError`.
fn decode_err_to_py(py: Python<'_>, err: DecodeError) -> PyErr {
    match err {
        DecodeError::InvalidFormat(msg) => PyValueError::new_err(msg),
        DecodeError::Zstd(msg) => match py
            .import("zstandard")
            .and_then(|m| m.getattr("ZstdError"))
            .and_then(|cls| cls.call1((msg.as_str(),)))
        {
            Ok(exc) => PyErr::from_value(exc),
            Err(_) => PyValueError::new_err(msg),
        },
    }
}

/// Return type of `decode_group`: `(values, times_or_none, time_unit_code, block_sizes,
/// series_or_none)`, where `series` is `(tags, series_block_counts)` for a tagged group.
type DecodedGroupPy<'py> = (
    Bound<'py, PyArray1<f64>>,
    Option<Bound<'py, PyArray1<i64>>>,
    u8,
    Bound<'py, PyArray1<i64>>,
    Option<(Vec<String>, Bound<'py, PyArray1<i64>>)>,
);

/// Decompresses, validates, and decodes a complete compressed block group without holding the GIL.
#[pyfunction]
fn decode_group<'py>(py: Python<'py>, payload: &[u8]) -> PyResult<DecodedGroupPy<'py>> {
    let decoded = py
        .detach(|| decoder::decode_group(payload))
        .map_err(|err| decode_err_to_py(py, err))?;
    let values = PyArray1::from_vec(py, decoded.values);
    let times = decoded.times.map(|ticks| PyArray1::from_vec(py, ticks));
    let block_sizes = PyArray1::from_vec(py, decoded.block_sizes);
    let series = decoded.series.map(|t| {
        let counts: Vec<i64> = t.block_counts.iter().map(|&c| c as i64).collect();
        (t.tags, PyArray1::from_vec(py, counts))
    });
    Ok((values, times, decoded.time_unit, block_sizes, series))
}

/// Returns the active bit-plane transposition backend: `"neon"`, `"sse2"`, or `"scalar"`.
#[pyfunction]
fn simd_path() -> &'static str {
    planes::SIMD_BACKEND
}

/// Returns the linked libzstd version as `(major, minor, release)`.
#[pyfunction]
fn zstd_version() -> (u32, u32, u32) {
    fluxcode_core::zstd_version()
}

/// Return type of `encode_group` and `encode_time_blocks`.
type EncodedGroupPy<'py> = (
    Bound<'py, PyBytes>,
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<f64>>,
    Option<Bound<'py, PyArray1<i64>>>,
);

/// Return type of `update_group`, `update_time_blocks`, and `replace_time_blocks`.
type UpdatedGroupPy<'py> = (
    Bound<'py, PyBytes>,
    Bound<'py, PyArray1<i64>>,
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<f64>>,
    Option<Bound<'py, PyArray1<i64>>>,
);

/// Converts a core `EncodedGroup` into its Python tuple representation.
fn encoded_group_to_py<'py>(py: Python<'py>, enc: group::EncodedGroup) -> EncodedGroupPy<'py> {
    (
        PyBytes::new(py, &enc.payload),
        PyArray1::from_vec(py, enc.block_min),
        PyArray1::from_vec(py, enc.block_max),
        PyArray1::from_vec(py, enc.block_mean),
        enc.block_start_times.map(|s| PyArray1::from_vec(py, s)),
    )
}

/// Converts a core `UpdatedGroup` into its Python tuple representation.
fn updated_group_to_py<'py>(py: Python<'py>, upd: group::UpdatedGroup) -> UpdatedGroupPy<'py> {
    (
        PyBytes::new(py, &upd.payload),
        PyArray1::from_vec(py, upd.indices),
        PyArray1::from_vec(py, upd.block_min),
        PyArray1::from_vec(py, upd.block_max),
        PyArray1::from_vec(py, upd.block_mean),
        upd.block_start_times.map(|s| PyArray1::from_vec(py, s)),
    )
}

/// Encodes and compresses a block group (untimed or timed) in a single GIL-detached Rust call.
#[pyfunction]
#[pyo3(signature = (
    samples, block_sizes, ticks, time_unit, time_error, snap, min_bits, max_bits, orders_mask,
    noise_factor, target_bits, grids, tolerance_exp, tol_step, layout, flush, zstd_levels,
    tag = None
))]
#[allow(clippy::too_many_arguments)]
fn encode_group<'py>(
    py: Python<'py>,
    samples: PyReadonlyArray1<f64>,
    block_sizes: PyReadonlyArray1<i64>,
    ticks: Option<PyReadonlyArray1<i64>>,
    time_unit: u8,
    time_error: f64,
    snap: bool,
    min_bits: u8,
    max_bits: u8,
    orders_mask: u8,
    noise_factor: f64,
    target_bits: f64,
    grids: u8,
    tolerance_exp: i16,
    tol_step: f64,
    layout: &str,
    flush: bool,
    zstd_levels: Vec<i32>,
    tag: Option<String>,
) -> PyResult<EncodedGroupPy<'py>> {
    let samples = samples.as_slice()?;
    let block_sizes = block_sizes.as_slice()?;
    let ticks_slice = match &ticks {
        Some(t) => Some(t.as_slice()?),
        None => None,
    };
    let layout = ResidualLayout::parse(layout).map_err(PyValueError::new_err)?;
    let params = EncodeParams {
        min_bits,
        max_bits,
        orders_mask,
        noise_factor,
        target_bits,
        grids,
        tolerance_exp,
        tol_step,
    };
    let encoded = py
        .detach(|| {
            group::encode_group(
                samples,
                block_sizes,
                ticks_slice,
                time_unit,
                time_error,
                snap,
                &params,
                layout,
                flush,
                &zstd_levels,
                tag.as_deref(),
            )
        })
        .map_err(|err| decode_err_to_py(py, err))?;
    Ok(encoded_group_to_py(py, encoded))
}

/// Encodes several tagged series into one block group. Series are passed flat: `samples`,
/// `block_sizes` (and `ticks`) concatenated in input order, with `series_block_counts` giving
/// each series' number of blocks. Returns the encoded group tuple plus `series_order` (each
/// stored series' input index).
#[pyfunction]
#[pyo3(signature = (
    tags, samples, block_sizes, series_block_counts, ticks, time_unit, time_error, min_bits,
    max_bits, orders_mask, noise_factor, target_bits, grids, tolerance_exps, tol_steps, layout,
    flush, zstd_levels, order
))]
#[allow(clippy::too_many_arguments)]
fn encode_tagged_group<'py>(
    py: Python<'py>,
    tags: Vec<String>,
    samples: PyReadonlyArray1<f64>,
    block_sizes: PyReadonlyArray1<i64>,
    series_block_counts: PyReadonlyArray1<i64>,
    ticks: Option<PyReadonlyArray1<i64>>,
    time_unit: u8,
    time_error: f64,
    min_bits: u8,
    max_bits: u8,
    orders_mask: u8,
    noise_factor: f64,
    target_bits: f64,
    grids: u8,
    tolerance_exps: PyReadonlyArray1<i16>,
    tol_steps: PyReadonlyArray1<f64>,
    layout: &str,
    flush: bool,
    zstd_levels: Vec<i32>,
    order: &str,
) -> PyResult<(EncodedGroupPy<'py>, Bound<'py, PyArray1<i64>>)> {
    let samples = samples.as_slice()?;
    let block_sizes = block_sizes.as_slice()?;
    let counts = series_block_counts.as_slice()?;
    let tol_exps = tolerance_exps.as_slice()?;
    let tol_steps = tol_steps.as_slice()?;
    let ticks_slice = match &ticks {
        Some(t) => Some(t.as_slice()?),
        None => None,
    };
    if counts.len() != tags.len() || counts.iter().any(|&c| c < 0) {
        return Err(PyValueError::new_err(
            "one non-negative block count per tag is required",
        ));
    }
    if tol_exps.len() != tags.len() || tol_steps.len() != tags.len() {
        return Err(PyValueError::new_err(
            "one tolerance_exp and tol_step per tag is required",
        ));
    }
    let total_blocks = counts
        .iter()
        .try_fold(0usize, |acc, &c| {
            usize::try_from(c).ok().and_then(|v| acc.checked_add(v))
        })
        .ok_or_else(|| PyValueError::new_err("series block counts overflow"))?;
    let total_samples = block_sizes
        .iter()
        .try_fold(0usize, |acc, &b| {
            usize::try_from(b).ok().and_then(|v| acc.checked_add(v))
        })
        .ok_or_else(|| PyValueError::new_err("block_sizes overflow"))?;
    if total_blocks != block_sizes.len()
        || total_samples != samples.len()
        || ticks_slice.is_some_and(|t| t.len() != samples.len())
    {
        return Err(PyValueError::new_err(
            "series block counts, block sizes, samples and times don't match",
        ));
    }
    let layout = ResidualLayout::parse(layout).map_err(PyValueError::new_err)?;
    let order = group::SeriesOrder::parse(order).map_err(PyValueError::new_err)?;
    let params = EncodeParams {
        min_bits,
        max_bits,
        orders_mask,
        noise_factor,
        target_bits,
        grids,
        tolerance_exp: fluxcode_core::grids::NO_FLOOR_EXP,
        tol_step: 0.0,
    };
    let mut series = Vec::with_capacity(tags.len());
    let (mut block_pos, mut sample_pos) = (0usize, 0usize);
    for (i, (tag, &count)) in tags.iter().zip(counts).enumerate() {
        let sizes = &block_sizes[block_pos..block_pos + count as usize];
        let n = sizes.iter().sum::<i64>() as usize;
        series.push(group::TaggedSeries {
            tag,
            samples: &samples[sample_pos..sample_pos + n],
            block_sizes: sizes,
            ticks: ticks_slice.map(|t| &t[sample_pos..sample_pos + n]),
            tolerance: Some((tol_exps[i], tol_steps[i])),
        });
        block_pos += count as usize;
        sample_pos += n;
    }
    let encoded = py
        .detach(|| {
            group::encode_tagged_group(
                &series,
                time_unit,
                time_error,
                &params,
                layout,
                flush,
                &zstd_levels,
                order,
            )
        })
        .map_err(|err| decode_err_to_py(py, err))?;
    let order: Vec<i64> = encoded.series_order.iter().map(|&i| i as i64).collect();
    Ok((
        encoded_group_to_py(py, encoded.group),
        PyArray1::from_vec(py, order),
    ))
}

/// Replaces or appends whole blocks in an existing compressed block group via binary splicing.
#[pyfunction]
#[pyo3(signature = (
    payload, indices, samples, block_sizes, ticks, time_error, min_bits, max_bits, orders_mask,
    noise_factor, target_bits, grids, tolerance_exp, tol_step, layout, flush, zstd_levels
))]
#[allow(clippy::too_many_arguments)]
fn update_group<'py>(
    py: Python<'py>,
    payload: &[u8],
    indices: PyReadonlyArray1<i64>,
    samples: PyReadonlyArray1<f64>,
    block_sizes: PyReadonlyArray1<i64>,
    ticks: Option<PyReadonlyArray1<i64>>,
    time_error: f64,
    min_bits: u8,
    max_bits: u8,
    orders_mask: u8,
    noise_factor: f64,
    target_bits: f64,
    grids: u8,
    tolerance_exp: i16,
    tol_step: f64,
    layout: &str,
    flush: bool,
    zstd_levels: Vec<i32>,
) -> PyResult<UpdatedGroupPy<'py>> {
    let indices = indices.as_slice()?;
    let samples = samples.as_slice()?;
    let block_sizes = block_sizes.as_slice()?;
    let ticks_slice = match &ticks {
        Some(t) => Some(t.as_slice()?),
        None => None,
    };
    let layout = ResidualLayout::parse(layout).map_err(PyValueError::new_err)?;
    let params = EncodeParams {
        min_bits,
        max_bits,
        orders_mask,
        noise_factor,
        target_bits,
        grids,
        tolerance_exp,
        tol_step,
    };
    let updated = py
        .detach(|| {
            group::update_group(
                payload,
                indices,
                samples,
                block_sizes,
                ticks_slice,
                time_error,
                &params,
                layout,
                flush,
                &zstd_levels,
            )
        })
        .map_err(|err| decode_err_to_py(py, err))?;
    Ok(updated_group_to_py(py, updated))
}

/// Partitions a timed series into fixed-duration blocks and encodes them in one Rust call.
#[pyfunction]
#[pyo3(signature = (
    samples, ticks, start_time, block_duration, time_unit, time_error, min_bits, max_bits,
    orders_mask, noise_factor, target_bits, grids, tolerance_exp, tol_step, layout, flush,
    zstd_levels, tag = None
))]
#[allow(clippy::too_many_arguments)]
fn encode_time_blocks<'py>(
    py: Python<'py>,
    samples: PyReadonlyArray1<f64>,
    ticks: PyReadonlyArray1<i64>,
    start_time: i64,
    block_duration: i64,
    time_unit: u8,
    time_error: f64,
    min_bits: u8,
    max_bits: u8,
    orders_mask: u8,
    noise_factor: f64,
    target_bits: f64,
    grids: u8,
    tolerance_exp: i16,
    tol_step: f64,
    layout: &str,
    flush: bool,
    zstd_levels: Vec<i32>,
    tag: Option<String>,
) -> PyResult<EncodedGroupPy<'py>> {
    let samples = samples.as_slice()?;
    let ticks = ticks.as_slice()?;
    let layout = ResidualLayout::parse(layout).map_err(PyValueError::new_err)?;
    let params = EncodeParams {
        min_bits,
        max_bits,
        orders_mask,
        noise_factor,
        target_bits,
        grids,
        tolerance_exp,
        tol_step,
    };
    let encoded = py
        .detach(|| {
            time_blocks::encode_time_blocks(
                samples,
                ticks,
                start_time,
                block_duration,
                time_unit,
                time_error,
                &params,
                layout,
                flush,
                &zstd_levels,
                tag.as_deref(),
            )
        })
        .map_err(|err| decode_err_to_py(py, err))?;
    Ok(encoded_group_to_py(py, encoded))
}

/// Applies timestamp-keyed upserts and range deletions to a time-partitioned block group.
#[pyfunction]
#[pyo3(signature = (
    payload, samples, ticks, start_time, block_duration, delete_ranges_flat, time_error,
    min_bits, max_bits, orders_mask, noise_factor, target_bits, grids, tolerance_exp, tol_step,
    layout, flush, zstd_levels
))]
#[allow(clippy::too_many_arguments)]
fn update_time_blocks<'py>(
    py: Python<'py>,
    payload: &[u8],
    samples: PyReadonlyArray1<f64>,
    ticks: PyReadonlyArray1<i64>,
    start_time: i64,
    block_duration: i64,
    delete_ranges_flat: PyReadonlyArray1<i64>,
    time_error: f64,
    min_bits: u8,
    max_bits: u8,
    orders_mask: u8,
    noise_factor: f64,
    target_bits: f64,
    grids: u8,
    tolerance_exp: i16,
    tol_step: f64,
    layout: &str,
    flush: bool,
    zstd_levels: Vec<i32>,
) -> PyResult<UpdatedGroupPy<'py>> {
    let samples = samples.as_slice()?;
    let ticks = ticks.as_slice()?;
    let ranges_flat = delete_ranges_flat.as_slice()?;
    if !ranges_flat.len().is_multiple_of(2) {
        return Err(PyValueError::new_err(
            "delete_ranges_flat length must be even",
        ));
    }
    let ranges: Vec<(i64, i64)> = ranges_flat
        .as_chunks::<2>()
        .0
        .iter()
        .map(|&[s, e]| (s, e))
        .collect();
    let layout = ResidualLayout::parse(layout).map_err(PyValueError::new_err)?;
    let params = EncodeParams {
        min_bits,
        max_bits,
        orders_mask,
        noise_factor,
        target_bits,
        grids,
        tolerance_exp,
        tol_step,
    };
    let updated = py
        .detach(|| {
            time_blocks::update_time_blocks(
                payload,
                samples,
                ticks,
                start_time,
                block_duration,
                &ranges,
                time_error,
                &params,
                layout,
                flush,
                &zstd_levels,
            )
        })
        .map_err(|err| decode_err_to_py(py, err))?;
    Ok(updated_group_to_py(py, updated))
}

/// Replaces whole declared blocks of a time-partitioned block group from source samples.
#[pyfunction]
#[pyo3(signature = (
    payload, indices, samples, ticks, start_time, block_duration, time_error, min_bits, max_bits,
    orders_mask, noise_factor, target_bits, grids, tolerance_exp, tol_step, layout, flush,
    zstd_levels
))]
#[allow(clippy::too_many_arguments)]
fn replace_time_blocks<'py>(
    py: Python<'py>,
    payload: &[u8],
    indices: PyReadonlyArray1<i64>,
    samples: PyReadonlyArray1<f64>,
    ticks: PyReadonlyArray1<i64>,
    start_time: i64,
    block_duration: i64,
    time_error: f64,
    min_bits: u8,
    max_bits: u8,
    orders_mask: u8,
    noise_factor: f64,
    target_bits: f64,
    grids: u8,
    tolerance_exp: i16,
    tol_step: f64,
    layout: &str,
    flush: bool,
    zstd_levels: Vec<i32>,
) -> PyResult<UpdatedGroupPy<'py>> {
    let indices = indices.as_slice()?;
    let samples = samples.as_slice()?;
    let ticks = ticks.as_slice()?;
    let layout = ResidualLayout::parse(layout).map_err(PyValueError::new_err)?;
    let params = EncodeParams {
        min_bits,
        max_bits,
        orders_mask,
        noise_factor,
        target_bits,
        grids,
        tolerance_exp,
        tol_step,
    };
    let updated = py
        .detach(|| {
            time_blocks::replace_time_blocks(
                payload,
                indices,
                samples,
                ticks,
                start_time,
                block_duration,
                time_error,
                &params,
                layout,
                flush,
                &zstd_levels,
            )
        })
        .map_err(|err| decode_err_to_py(py, err))?;
    Ok(updated_group_to_py(py, updated))
}

/// Return type of `snap_ticks`: `(rounded_ticks, max_moves)`.
type SnappedTicksPy<'py> = (Bound<'py, PyArray1<i64>>, Bound<'py, PyArray1<i64>>);

/// Applies lossy `time_error` rounding across all blocks of a series and reconciles boundaries.
///
/// Returns `(rounded_ticks, max_moves)` as contiguous int64 arrays.
#[pyfunction]
fn snap_ticks<'py>(
    py: Python<'py>,
    ticks: PyReadonlyArray1<i64>,
    block_sizes: PyReadonlyArray1<i64>,
    time_error: f64,
) -> PyResult<SnappedTicksPy<'py>> {
    let ticks = ticks.as_slice()?;
    let block_sizes = block_sizes.as_slice()?;
    let mut offsets = Vec::with_capacity(block_sizes.len() + 1);
    offsets.push(0usize);
    let mut total = 0usize;
    for &sz in block_sizes {
        if sz < 0 {
            return Err(PyValueError::new_err("block_sizes must be non-negative"));
        }
        total = total
            .checked_add(sz as usize)
            .ok_or_else(|| PyValueError::new_err("block_sizes sum overflows"))?;
        offsets.push(total);
    }
    if total != ticks.len() {
        return Err(PyValueError::new_err(
            "sum of block_sizes must equal len(ticks)",
        ));
    }
    let (rounded, moves) = py
        .detach(|| time_rounding::snap_ticks(ticks, &offsets, time_error, None, None, None))
        .map_err(PyValueError::new_err)?;
    let out_ticks = match rounded {
        Some(v) => PyArray1::from_vec(py, v),
        None => PyArray1::from_slice(py, ticks),
    };
    Ok((out_ticks, PyArray1::from_vec(py, moves)))
}

/// Losslessly demultiplexes a tagged block group into per-tag standalone block groups.
#[pyfunction]
#[pyo3(signature = (payload, tags, layout, flush, zstd_levels, keep_tag))]
fn split_tagged_group<'py>(
    py: Python<'py>,
    payload: &[u8],
    tags: Option<Vec<String>>,
    layout: &str,
    flush: bool,
    zstd_levels: Vec<i32>,
    keep_tag: bool,
) -> PyResult<Vec<(String, Bound<'py, PyBytes>)>> {
    let layout = ResidualLayout::parse(layout).map_err(PyValueError::new_err)?;
    let split = py
        .detach(|| {
            let filter_refs: Option<Vec<&str>> = tags
                .as_ref()
                .map(|v| v.iter().map(String::as_str).collect());
            group::split_tagged_group(
                payload,
                filter_refs.as_deref(),
                layout,
                flush,
                &zstd_levels,
                keep_tag,
            )
        })
        .map_err(|err| decode_err_to_py(py, err))?;
    Ok(split
        .into_iter()
        .map(|(tag, bytes)| (tag, PyBytes::new(py, &bytes)))
        .collect())
}

/// Losslessly slices blocks `[start_block, end_block)` from a single-series or untagged group.
#[pyfunction]
#[pyo3(signature = (payload, start_block, end_block, layout, flush, zstd_levels))]
fn slice_group_blocks<'py>(
    py: Python<'py>,
    payload: &[u8],
    start_block: usize,
    end_block: usize,
    layout: &str,
    flush: bool,
    zstd_levels: Vec<i32>,
) -> PyResult<Bound<'py, PyBytes>> {
    let layout = ResidualLayout::parse(layout).map_err(PyValueError::new_err)?;
    let out = py
        .detach(|| {
            group::slice_group_blocks(payload, start_block, end_block, layout, flush, &zstd_levels)
        })
        .map_err(|err| decode_err_to_py(py, err))?;
    Ok(PyBytes::new(py, &out))
}

/// Losslessly concatenates one or more non-overlapping single-series (or untagged) block groups.
#[pyfunction]
#[pyo3(signature = (payloads, layout, flush, zstd_levels))]
fn concat_groups<'py>(
    py: Python<'py>,
    payloads: Vec<Bound<'py, PyBytes>>,
    layout: &str,
    flush: bool,
    zstd_levels: Vec<i32>,
) -> PyResult<Bound<'py, PyBytes>> {
    let layout = ResidualLayout::parse(layout).map_err(PyValueError::new_err)?;
    let slices: Vec<&[u8]> = payloads.iter().map(|b| b.as_bytes()).collect();
    let out = py
        .detach(|| group::concat_groups(&slices, layout, flush, &zstd_levels))
        .map_err(|err| decode_err_to_py(py, err))?;
    Ok(PyBytes::new(py, &out))
}

/// Single-pass timestamp-keyed upsert and range deletion for a timed single-series (or untagged)
/// block group, carrying untouched blocks over verbatim without re-quantizing.
#[pyfunction]
#[pyo3(signature = (
    payload, samples, ticks, delete_ranges_flat, start_time, end_time, fixed_block_len,
    preferred_size, preferred_durations, max_block_len, min_bits, max_bits, orders_mask,
    noise_factor, target_bits, grids, tolerance_exp, tol_step, layout, flush, zstd_levels
))]
#[allow(clippy::too_many_arguments)]
fn upsert_group<'py>(
    py: Python<'py>,
    payload: &[u8],
    samples: PyReadonlyArray1<f64>,
    ticks: PyReadonlyArray1<i64>,
    delete_ranges_flat: PyReadonlyArray1<i64>,
    start_time: Option<i64>,
    end_time: Option<i64>,
    fixed_block_len: Option<usize>,
    preferred_size: usize,
    preferred_durations: Option<PyReadonlyArray1<i64>>,
    max_block_len: usize,
    min_bits: u8,
    max_bits: u8,
    orders_mask: u8,
    noise_factor: f64,
    target_bits: f64,
    grids: u8,
    tolerance_exp: i16,
    tol_step: f64,
    layout: &str,
    flush: bool,
    zstd_levels: Vec<i32>,
) -> PyResult<UpdatedGroupPy<'py>> {
    let samples = samples.as_slice()?;
    let ticks = ticks.as_slice()?;
    let ranges_flat = delete_ranges_flat.as_slice()?;
    if !ranges_flat.len().is_multiple_of(2) {
        return Err(PyValueError::new_err(
            "delete_ranges_flat must have an even number of elements",
        ));
    }
    let ranges: Vec<(i64, i64)> = ranges_flat
        .as_chunks::<2>()
        .0
        .iter()
        .map(|&[a, b]| (a, b))
        .collect();
    let sizing = match fixed_block_len {
        Some(bl) => group::BlockSizing::Fixed(bl),
        None => {
            let durs = preferred_durations
                .ok_or_else(|| {
                    PyValueError::new_err(
                        "preferred_durations required when fixed_block_len is None",
                    )
                })?
                .as_slice()?
                .to_vec();
            if durs.is_empty() || durs.iter().any(|&d| d <= 0) {
                return Err(PyValueError::new_err(
                    "preferred_durations must be non-empty positive integers",
                ));
            }
            group::BlockSizing::Time {
                preferred_size,
                preferred_durations: durs,
                max_block_len,
            }
        }
    };
    let layout = ResidualLayout::parse(layout).map_err(PyValueError::new_err)?;
    let params = EncodeParams {
        min_bits,
        max_bits,
        orders_mask,
        noise_factor,
        target_bits,
        grids,
        tolerance_exp,
        tol_step,
    };
    let updated = py
        .detach(|| {
            group::upsert_group(
                payload,
                samples,
                ticks,
                &ranges,
                start_time,
                end_time,
                &sizing,
                &params,
                layout,
                flush,
                &zstd_levels,
            )
        })
        .map_err(|err| decode_err_to_py(py, err))?;
    Ok(updated_group_to_py(py, updated))
}

/// Registers the `fluxcode_rs` Python extension functions and policy constants.
#[pymodule]
fn fluxcode_rs(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(decode_group, m)?)?;
    m.add_function(wrap_pyfunction!(encode_group, m)?)?;
    m.add_function(wrap_pyfunction!(encode_tagged_group, m)?)?;
    m.add_function(wrap_pyfunction!(split_tagged_group, m)?)?;
    m.add_function(wrap_pyfunction!(slice_group_blocks, m)?)?;
    m.add_function(wrap_pyfunction!(concat_groups, m)?)?;
    m.add_function(wrap_pyfunction!(upsert_group, m)?)?;
    m.add_function(wrap_pyfunction!(update_group, m)?)?;
    m.add_function(wrap_pyfunction!(encode_time_blocks, m)?)?;
    m.add_function(wrap_pyfunction!(update_time_blocks, m)?)?;
    m.add_function(wrap_pyfunction!(replace_time_blocks, m)?)?;
    m.add_function(wrap_pyfunction!(snap_ticks, m)?)?;
    m.add_function(wrap_pyfunction!(zstd_version, m)?)?;
    m.add_function(wrap_pyfunction!(simd_path, m)?)?;
    // Version gate checked by `fluxcode/_compress.py` before loading this extension.
    m.add("INTERFACE_VERSION", INTERFACE_VERSION)?;
    // Compression-policy constants mirrored in `fluxcode/_compress.py` and verified by tests.
    m.add("FLUSH_MIN_DENSITY", compress::FLUSH_MIN_DENSITY)?;
    m.add("FLUSH_MIN_PLANE_BYTES", compress::FLUSH_MIN_PLANE_BYTES)?;
    m.add("SERIES_FLUSH_MIN_BYTES", compress::SERIES_FLUSH_MIN_BYTES)?;
    m.add("BYTE_PLANES_BIT", compress::BYTE_PLANES_BIT)?;
    m.add("BYTE_PLANES_MAX_SHARE", compress::BYTE_PLANES_MAX_SHARE)?;
    Ok(())
}
