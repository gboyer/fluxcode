// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Garry Boyer
//! PyO3 extension module wrapping `signewton_codec` without holding the GIL.
//!
//! All algorithmic work, compression-effort policy, tolerance-step math, epoch-aligned block
//! sizing, and contiguous-range detection live in `signewton_codec` (pure Rust, zero Python
//! dependencies). This crate validates NumPy slices and Python arguments under the GIL, releases
//! the GIL via `Python::detach`, delegates to `signewton_codec`, and converts results back into
//! Python objects.

use numpy::{PyArray1, PyReadonlyArray1};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyBytes;
use signewton_codec::api::{self, check_absolute_tolerance, Effort, SplitOptions};
use signewton_codec::compress;
use signewton_codec::decoder::DecodeError;
use signewton_codec::encoder::EncodeParams;
use signewton_codec::grids::{tolerance_exponent, tolerance_step, NO_FLOOR_EXP};
use signewton_codec::group;
use signewton_codec::noise;
use signewton_codec::planes;
use signewton_codec::time_rounding;

/// Lockstep interface version checked by `signewton/codec/_compress.py` (`RUST_INTERFACE_VERSION`).
///
/// `signewton.codec` and `signewton_rs` are always developed and deployed in lockstep—no cross-version
/// ABI compatibility is intended. Bump this freely whenever the Python↔Rust boundary changes.
const INTERFACE_VERSION: u32 = 20;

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
        .detach(|| api::decode_group(payload))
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
    signewton_codec::zstd_version()
}

/// Returns `(layout, flush, zstd_levels)` for an effort level in `1..=9`.
#[pyfunction]
fn effort_policy(effort: u8) -> PyResult<(&'static str, bool, Vec<i32>)> {
    let policy = Effort::new(effort)
        .map_err(|e| PyValueError::new_err(e.to_string()))?
        .policy();
    Ok((
        policy.layout.as_str(),
        policy.flush,
        policy.zstd_levels.to_vec(),
    ))
}

/// Computes epoch-aligned block sizes for a validated 1D int64 `ticks` array.
#[pyfunction]
fn time_block_sizes<'py>(
    py: Python<'py>,
    ticks: PyReadonlyArray1<i64>,
    preferred_size: usize,
    preferred_durations: PyReadonlyArray1<i64>,
    max_block_len: usize,
) -> PyResult<Bound<'py, PyArray1<i64>>> {
    let ticks = ticks.as_slice()?;
    let durs = preferred_durations.as_slice()?;
    let sizes = py
        .detach(|| api::time_block_sizes_ticks(ticks, preferred_size, durs, max_block_len))
        .map_err(|err| decode_err_to_py(py, err))?;
    Ok(PyArray1::from_vec(py, sizes))
}

/// Finds contiguous `[start, end)` tick regions covered by `ticks`, returned as a flat `2*k`
/// int64 array `[start_0, end_0, start_1, end_1, ...]`.
#[pyfunction]
#[pyo3(signature = (ticks, max_gap = None, deadband = None))]
fn contiguous_ranges<'py>(
    py: Python<'py>,
    ticks: PyReadonlyArray1<i64>,
    max_gap: Option<i64>,
    deadband: Option<i64>,
) -> PyResult<Bound<'py, PyArray1<i64>>> {
    let ticks = ticks.as_slice()?;
    let ranges = py
        .detach(|| api::contiguous_ranges(ticks, max_gap, deadband))
        .map_err(|err| decode_err_to_py(py, err))?;
    let mut flat = Vec::with_capacity(ranges.len() * 2);
    for (start, end) in ranges {
        flat.push(start);
        flat.push(end);
    }
    Ok(PyArray1::from_vec(py, flat))
}

/// Return type of `encode_group` and `encode_tagged_group`.
type EncodedGroupPy<'py> = (
    Bound<'py, PyBytes>,
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<f64>>,
    Option<Bound<'py, PyArray1<i64>>>,
);

/// Return type of `update_group` and `upsert_group`.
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
    noise_factor, target_bits, grids, absolute_tolerance, effort, tag = None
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
    absolute_tolerance: f64,
    effort: u8,
    tag: Option<String>,
) -> PyResult<EncodedGroupPy<'py>> {
    let samples = samples.as_slice()?;
    let block_sizes = block_sizes.as_slice()?;
    let ticks_slice = match &ticks {
        Some(t) => Some(t.as_slice()?),
        None => None,
    };
    let tol = check_absolute_tolerance(absolute_tolerance)
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    let policy = Effort::new(effort)
        .map_err(|e| PyValueError::new_err(e.to_string()))?
        .policy();
    let params = EncodeParams {
        min_bits,
        max_bits,
        orders_mask,
        noise_factor,
        target_bits,
        grids,
        tolerance_exp: tolerance_exponent(tol),
        tol_step: tolerance_step(tol),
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
                policy.layout,
                policy.flush,
                policy.zstd_levels,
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
    max_bits, orders_mask, noise_factor, target_bits, grids, absolute_tolerances, effort, order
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
    absolute_tolerances: PyReadonlyArray1<f64>,
    effort: u8,
    order: &str,
) -> PyResult<(EncodedGroupPy<'py>, Bound<'py, PyArray1<i64>>)> {
    let samples = samples.as_slice()?;
    let block_sizes = block_sizes.as_slice()?;
    let counts = series_block_counts.as_slice()?;
    let tolerances = absolute_tolerances.as_slice()?;
    let ticks_slice = match &ticks {
        Some(t) => Some(t.as_slice()?),
        None => None,
    };
    if counts.len() != tags.len() || counts.iter().any(|&c| c < 0) {
        return Err(PyValueError::new_err(
            "one non-negative block count per tag is required",
        ));
    }
    if tolerances.len() != tags.len() {
        return Err(PyValueError::new_err(
            "one absolute_tolerance per tag is required",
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
    let policy = Effort::new(effort)
        .map_err(|e| PyValueError::new_err(e.to_string()))?
        .policy();
    let order = group::SeriesOrder::parse(order).map_err(PyValueError::new_err)?;
    let params = EncodeParams {
        min_bits,
        max_bits,
        orders_mask,
        noise_factor,
        target_bits,
        grids,
        tolerance_exp: NO_FLOOR_EXP,
        tol_step: 0.0,
    };
    let mut series = Vec::with_capacity(tags.len());
    let (mut block_pos, mut sample_pos) = (0usize, 0usize);
    for (i, (tag, &count)) in tags.iter().zip(counts).enumerate() {
        let tol = check_absolute_tolerance(tolerances[i])
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        let sizes = &block_sizes[block_pos..block_pos + count as usize];
        let n = sizes.iter().sum::<i64>() as usize;
        series.push(group::TaggedSeries {
            tag,
            samples: &samples[sample_pos..sample_pos + n],
            block_sizes: sizes,
            ticks: ticks_slice.map(|t| &t[sample_pos..sample_pos + n]),
            tolerance: Some((tolerance_exponent(tol), tolerance_step(tol))),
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
                policy.layout,
                policy.flush,
                policy.zstd_levels,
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
    noise_factor, target_bits, grids, absolute_tolerance, effort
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
    absolute_tolerance: f64,
    effort: u8,
) -> PyResult<UpdatedGroupPy<'py>> {
    let indices = indices.as_slice()?;
    let samples = samples.as_slice()?;
    let block_sizes = block_sizes.as_slice()?;
    let ticks_slice = match &ticks {
        Some(t) => Some(t.as_slice()?),
        None => None,
    };
    let tol = check_absolute_tolerance(absolute_tolerance)
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    let policy = Effort::new(effort)
        .map_err(|e| PyValueError::new_err(e.to_string()))?
        .policy();
    let params = EncodeParams {
        min_bits,
        max_bits,
        orders_mask,
        noise_factor,
        target_bits,
        grids,
        tolerance_exp: tolerance_exponent(tol),
        tol_step: tolerance_step(tol),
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
                policy.layout,
                policy.flush,
                policy.zstd_levels,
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
#[pyo3(signature = (payload, tags, effort, keep_tag))]
fn split_tagged_group<'py>(
    py: Python<'py>,
    payload: &[u8],
    tags: Option<Vec<String>>,
    effort: u8,
    keep_tag: bool,
) -> PyResult<Vec<(String, Bound<'py, PyBytes>)>> {
    let effort = Effort::new(effort).map_err(|e| PyValueError::new_err(e.to_string()))?;
    let opts = SplitOptions { effort, keep_tag };
    let split = py
        .detach(|| {
            let filter_refs: Option<Vec<&str>> = tags
                .as_ref()
                .map(|v| v.iter().map(String::as_str).collect());
            api::split_tagged(payload, filter_refs.as_deref(), &opts)
        })
        .map_err(|err| decode_err_to_py(py, err))?;
    Ok(split
        .into_iter()
        .map(|(tag, bytes)| (tag, PyBytes::new(py, &bytes)))
        .collect())
}

/// Losslessly slices blocks `[start_block, end_block)` from a single-series or untagged group.
#[pyfunction]
#[pyo3(signature = (payload, start_block, end_block, effort))]
fn slice_group_blocks<'py>(
    py: Python<'py>,
    payload: &[u8],
    start_block: usize,
    end_block: usize,
    effort: u8,
) -> PyResult<Bound<'py, PyBytes>> {
    let effort = Effort::new(effort).map_err(|e| PyValueError::new_err(e.to_string()))?;
    let out = py
        .detach(|| api::slice_blocks(payload, start_block, end_block, effort))
        .map_err(|err| decode_err_to_py(py, err))?;
    Ok(PyBytes::new(py, &out))
}

/// Losslessly concatenates one or more non-overlapping single-series (or untagged) block groups.
#[pyfunction]
#[pyo3(signature = (payloads, effort))]
fn concat_groups<'py>(
    py: Python<'py>,
    payloads: Vec<Bound<'py, PyBytes>>,
    effort: u8,
) -> PyResult<Bound<'py, PyBytes>> {
    let effort = Effort::new(effort).map_err(|e| PyValueError::new_err(e.to_string()))?;
    let slices: Vec<&[u8]> = payloads.iter().map(|b| b.as_bytes()).collect();
    let out = py
        .detach(|| api::concat(&slices, effort))
        .map_err(|err| decode_err_to_py(py, err))?;
    Ok(PyBytes::new(py, &out))
}

/// Single-pass timestamp-keyed upsert and range deletion for a timed single-series (or untagged)
/// block group, carrying untouched blocks over verbatim without re-quantizing.
#[pyfunction]
#[pyo3(signature = (
    payload, samples, ticks, delete_ranges_flat, start_time, end_time, fixed_block_len,
    preferred_size, preferred_durations, max_block_len, min_bits, max_bits, orders_mask,
    noise_factor, target_bits, grids, absolute_tolerance, effort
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
    absolute_tolerance: f64,
    effort: u8,
) -> PyResult<UpdatedGroupPy<'py>> {
    let samples = samples.as_slice()?;
    let ticks = ticks.as_slice()?;
    let ranges_flat = delete_ranges_flat.as_slice()?;
    if !ranges_flat.len().is_multiple_of(2) {
        return Err(PyValueError::new_err(
            "delete_ranges_flat must have an even number of elements",
        ));
    }
    let raw_ranges: Vec<(i64, i64)> = ranges_flat
        .as_chunks::<2>()
        .0
        .iter()
        .map(|&[a, b]| (a, b))
        .collect();
    let ranges = api::normalize_delete_ranges(&raw_ranges)
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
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
    let tol = check_absolute_tolerance(absolute_tolerance)
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    let policy = Effort::new(effort)
        .map_err(|e| PyValueError::new_err(e.to_string()))?
        .policy();
    let params = EncodeParams {
        min_bits,
        max_bits,
        orders_mask,
        noise_factor,
        target_bits,
        grids,
        tolerance_exp: tolerance_exponent(tol),
        tol_step: tolerance_step(tol),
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
                policy.layout,
                policy.flush,
                policy.zstd_levels,
            )
        })
        .map_err(|err| decode_err_to_py(py, err))?;
    Ok(updated_group_to_py(py, updated))
}

/// Estimates a series' white-noise standard deviation and whiteness gate share `(sigma, rho_share)`.
#[pyfunction]
#[pyo3(signature = (samples, ticks=None))]
fn estimate_noise(
    py: Python<'_>,
    samples: PyReadonlyArray1<'_, f64>,
    ticks: Option<PyReadonlyArray1<'_, i64>>,
) -> PyResult<(f64, f64)> {
    let samples = samples.as_slice()?;
    let ticks_slice: &[i64] = match ticks.as_ref() {
        Some(t) => {
            let s = t.as_slice()?;
            if s.len() != samples.len() {
                return Err(PyValueError::new_err(
                    "ticks and samples must have the same length",
                ));
            }
            s
        }
        None => &[],
    };
    Ok(py.detach(|| noise::estimate_series_noise(samples, ticks_slice)))
}

/// Registers the `signewton_rs` Python extension functions and policy constants.
#[pymodule]
fn signewton_rs(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(decode_group, m)?)?;
    m.add_function(wrap_pyfunction!(encode_group, m)?)?;
    m.add_function(wrap_pyfunction!(encode_tagged_group, m)?)?;
    m.add_function(wrap_pyfunction!(split_tagged_group, m)?)?;
    m.add_function(wrap_pyfunction!(slice_group_blocks, m)?)?;
    m.add_function(wrap_pyfunction!(concat_groups, m)?)?;
    m.add_function(wrap_pyfunction!(upsert_group, m)?)?;
    m.add_function(wrap_pyfunction!(update_group, m)?)?;
    m.add_function(wrap_pyfunction!(snap_ticks, m)?)?;
    m.add_function(wrap_pyfunction!(time_block_sizes, m)?)?;
    m.add_function(wrap_pyfunction!(contiguous_ranges, m)?)?;
    m.add_function(wrap_pyfunction!(effort_policy, m)?)?;
    m.add_function(wrap_pyfunction!(estimate_noise, m)?)?;
    m.add_function(wrap_pyfunction!(zstd_version, m)?)?;
    m.add_function(wrap_pyfunction!(simd_path, m)?)?;
    // Version gate checked by `signewton/codec/_compress.py` before loading this extension.
    m.add("INTERFACE_VERSION", INTERFACE_VERSION)?;
    // Compression-policy constants re-exported by `signewton/codec/_compress.py`.
    m.add("FLUSH_MIN_DENSITY", compress::FLUSH_MIN_DENSITY)?;
    m.add("FLUSH_MIN_PLANE_BYTES", compress::FLUSH_MIN_PLANE_BYTES)?;
    m.add("SERIES_FLUSH_MIN_BYTES", compress::SERIES_FLUSH_MIN_BYTES)?;
    m.add("BYTE_PLANES_BIT", compress::BYTE_PLANES_BIT)?;
    m.add("BYTE_PLANES_MAX_SHARE", compress::BYTE_PLANES_MAX_SHARE)?;
    m.add("TRIAL_MIN_PLANE_BYTES", compress::TRIAL_MIN_PLANE_BYTES)?;
    m.add(
        "ENTROPY_FLUSH_PENALTY_BYTES",
        compress::ENTROPY_FLUSH_PENALTY_BYTES,
    )?;
    m.add("NOISE_GATE", noise::NOISE_GATE)?;
    Ok(())
}
