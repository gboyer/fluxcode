# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Garry Boyer
"""Block-group orchestration: thin wrappers delegating encoding, decoding, and splicing
to ``fluxcode_rs``.
"""

from collections.abc import Iterable, Mapping, Sequence
from typing import cast

import numpy as np
import numpy.typing as npt

from . import _args, _compress, _format, _sizing
from ._args import RangesLike, TimeLike
from ._sizing import DEFAULT_TIME_BLOCK_SIZING, TimeBlockSizing
from ._types import (
    DEFAULT_EFFORT,
    DecodedGroup,
    EncodedGroup,
    EncodedSeries,
    Params,
    UpdatedGroup,
    check_absolute_tolerance,
    check_effort,
)


def kernel_args(
    params: Params, absolute_tolerance: float = 0.0
) -> tuple[int, int, int, float, float, int, int, float]:
    """Converts ``Params`` and ``absolute_tolerance`` into the positional scalar
    arguments expected by ``fluxcode_rs``.
    """
    tol = check_absolute_tolerance(absolute_tolerance)
    return (
        params.min_quantize_bits,
        params.max_quantize_bits,
        sum(1 << order for order in params.diff_orders),
        float(params.noise_floor_sigma),
        float(params.target_bits_per_sample or 0.0),
        _format.GRIDS_LEVELS[params.grids],
        _format.tolerance_exponent(tol),
        _format.tolerance_step(tol),
    )


def time_dtype(time_unit: int) -> np.dtype[np.datetime64]:
    """Returns the NumPy ``datetime64`` dtype corresponding to a ``TimeUnitCode``
    integer.
    """
    return cast(
        np.dtype[np.datetime64],
        np.dtype(f"datetime64[{_format.TIME_UNIT_NAMES[time_unit]}]"),
    )


def encode(
    samples: np.ndarray,
    block_sizes: np.ndarray,
    params: Params,
    ticks: np.ndarray | None = None,
    time_unit: int = 0,
    *,
    snap: bool = True,
    tag: str | None = None,
    absolute_tolerance: float = 0.0,
    effort: int = DEFAULT_EFFORT,
) -> EncodedGroup:
    """Encodes blocks of samples (and optional ticks) into a compressed block group,
    tagged when ``tag`` is given.
    """
    _args.check_group_counts(block_sizes.shape[0], samples.shape[0], block_sizes)
    effort_policy = _compress.EFFORTS[check_effort(effort)]
    payload, block_min, block_max, block_mean, starts = _compress._rust.encode_group(
        np.ascontiguousarray(samples, np.float64),
        np.ascontiguousarray(block_sizes, np.int64),
        None if ticks is None else np.ascontiguousarray(ticks, np.int64),
        time_unit,
        float(params.time_error),
        snap,
        *kernel_args(params, absolute_tolerance),
        effort_policy.layout,
        effort_policy.flush,
        list(effort_policy.zstd_levels),
        tag,
    )
    start_times = None if starts is None else starts.view(time_dtype(time_unit))
    if tag is None:
        return EncodedGroup(payload, block_min, block_max, block_mean, start_times)
    counts = np.array([block_sizes.shape[0]], np.int64)
    return EncodedGroup(
        payload, block_min, block_max, block_mean, start_times, (tag,), counts
    )


def encode_tagged(
    tags: list[str],
    samples: list[np.ndarray],
    block_sizes: list[np.ndarray],
    params: Params,
    ticks: list[np.ndarray] | None,
    time_unit: int,
    order: str,
    tolerances: list[float] | None = None,
    effort: int = DEFAULT_EFFORT,
) -> EncodedGroup:
    """Encodes several tagged series into one block group, stored in ``order``."""
    if not tags:
        raise ValueError("a tagged block group holds 1 to 65535 series, got 0")
    effort_policy = _compress.EFFORTS[check_effort(effort)]
    tols = (
        [0.0] * len(tags)
        if tolerances is None
        else [check_absolute_tolerance(t) for t in tolerances]
    )
    tol_exps = np.array([_format.tolerance_exponent(t) for t in tols], np.int16)
    tol_steps = np.array([_format.tolerance_step(t) for t in tols], np.float64)
    flat_ticks = None if ticks is None else np.concatenate(ticks).astype(np.int64)
    (payload, block_min, block_max, block_mean, starts), stored = (
        _compress._rust.encode_tagged_group(
            tags,
            np.ascontiguousarray(np.concatenate(samples), np.float64),
            np.ascontiguousarray(np.concatenate(block_sizes), np.int64),
            np.array([s.shape[0] for s in block_sizes], np.int64),
            flat_ticks,
            time_unit,
            float(params.time_error),
            *kernel_args(params)[:6],
            tol_exps,
            tol_steps,
            effort_policy.layout,
            effort_policy.flush,
            list(effort_policy.zstd_levels),
            order,
        )
    )
    start_times = None if starts is None else starts.view(time_dtype(time_unit))
    stored_list = stored.tolist()
    return EncodedGroup(
        payload,
        block_min,
        block_max,
        block_mean,
        start_times,
        tuple(tags[i] for i in stored_list),
        np.array([block_sizes[i].shape[0] for i in stored_list], np.int64),
    )


def encode_series(
    samples: np.ndarray,
    block_len: int,
    blocks_per_group: int,
    ticks: np.ndarray | None,
    time_unit: int,
    params: Params,
    *,
    absolute_tolerance: float = 0.0,
    effort: int = DEFAULT_EFFORT,
) -> EncodedSeries:
    """Encodes an arbitrary-length series as a sequence of fixed-size compressed block
    groups.
    """
    check_effort(effort)
    check_absolute_tolerance(absolute_tolerance)
    samples_per_group = blocks_per_group * block_len
    num_blocks = -(-min(samples_per_group, samples.shape[0]) // block_len)
    _args.check_group_counts(num_blocks, min(samples_per_group, samples.shape[0]))
    if ticks is not None:
        group_starts = np.arange(samples_per_group, ticks.shape[0], samples_per_group)
        decreases = group_starts[ticks[group_starts] < ticks[group_starts - 1]]
        if decreases.shape[0]:
            raise _args.decrease_error(ticks, int(decreases[0]))
        ticks, _ = _compress._rust.snap_ticks(
            np.ascontiguousarray(ticks, np.int64),
            np.ascontiguousarray(
                _args.fixed_sizes(ticks.shape[0], block_len), np.int64
            ),
            float(params.time_error),
        )
    parts: list[EncodedGroup] = []
    for idx in range(0, samples.shape[0], samples_per_group):
        chunk = samples[idx : idx + samples_per_group]
        parts.append(
            encode(
                chunk,
                _args.fixed_sizes(chunk.shape[0], block_len),
                params,
                None if ticks is None else ticks[idx : idx + samples_per_group],
                time_unit,
                snap=False,
                absolute_tolerance=absolute_tolerance,
                effort=effort,
            )
        )
    return EncodedSeries(parts)


def decode(group: bytes) -> DecodedGroup:
    """Decompresses and decodes all blocks of a block group."""
    values, ticks, time_unit, block_sizes, series = _compress._rust.decode_group(group)
    times = None if ticks is None else ticks.view(time_dtype(time_unit))
    if series is None:
        return DecodedGroup(values, times, block_sizes)
    return DecodedGroup(values, times, block_sizes, tuple(series[0]), series[1])


def update(
    group: bytes,
    blocks: Mapping[int, npt.ArrayLike],
    params: Params,
    times: Mapping[int, npt.ArrayLike] | None,
    time_unit: str | None = None,
    *,
    absolute_tolerance: float = 0.0,
    effort: int = DEFAULT_EFFORT,
) -> UpdatedGroup:
    """Validates block-update arguments and splices replacement/appended blocks into
    ``group``.
    """
    header = _format.unpack_header(group)
    _args.check_stored_time_unit(time_unit, header.time_unit)
    indices, samples, sizes, ticks = _args.update_blocks(
        blocks, times, header.time_unit
    )
    effort_policy = _compress.EFFORTS[check_effort(effort)]
    payload, out_indices, block_min, block_max, block_mean, starts = (
        _compress._rust.update_group(
            group,
            np.ascontiguousarray(indices, np.int64),
            np.ascontiguousarray(samples, np.float64),
            np.ascontiguousarray(sizes, np.int64),
            None if ticks is None else np.ascontiguousarray(ticks, np.int64),
            float(params.time_error),
            *kernel_args(params, absolute_tolerance),
            effort_policy.layout,
            effort_policy.flush,
            list(effort_policy.zstd_levels),
        )
    )
    start_times = None if starts is None else starts.view(time_dtype(header.time_unit))
    return UpdatedGroup(
        payload, out_indices, block_min, block_max, block_mean, start_times
    )


def split_tagged(
    payload: bytes,
    tags: Iterable[str] | None = None,
    *,
    effort: int = DEFAULT_EFFORT,
    keep_tag: bool = True,
) -> dict[str, bytes]:
    """Losslessly demultiplexes a tagged group into per-tag standalone payloads."""
    effort_policy = _compress.EFFORTS[check_effort(effort)]
    tag_list = None if tags is None else list(tags)
    pairs = _compress._rust.split_tagged_group(
        payload,
        tag_list,
        effort_policy.layout,
        effort_policy.flush,
        list(effort_policy.zstd_levels),
        bool(keep_tag),
    )
    return dict(pairs)


def concat(
    payloads: Sequence[bytes | bytearray | memoryview],
    *,
    effort: int = DEFAULT_EFFORT,
) -> bytes:
    """Losslessly concatenates one or more non-overlapping single-series (or untagged)
    block groups into a single block group without re-quantizing.
    """
    effort_policy = _compress.EFFORTS[check_effort(effort)]
    raw_list = [p if isinstance(p, bytes) else bytes(p) for p in payloads]
    return _compress._rust.concat_groups(
        raw_list,
        effort_policy.layout,
        effort_policy.flush,
        list(effort_policy.zstd_levels),
    )


def upsert(
    payload: bytes,
    samples: npt.ArrayLike,
    times: npt.ArrayLike,
    params: Params,
    *,
    delete_ranges: RangesLike | None = None,
    start_time: TimeLike | None = None,
    end_time: TimeLike | None = None,
    block_sizing: int | TimeBlockSizing = DEFAULT_TIME_BLOCK_SIZING,
    time_unit: str | None = None,
    absolute_tolerance: float = 0.0,
    effort: int = DEFAULT_EFFORT,
) -> UpdatedGroup:
    """Single-pass Rust upsert and range deletion for a timed single-series (or
    untagged) block group, carrying untouched blocks over verbatim without
    re-quantizing.
    """
    header = _format.unpack_header(payload)
    if header.time_unit == 0:
        raise ValueError("the block group has no time axis: use update")
    if header.num_series > 1:
        raise ValueError(
            "cannot upsert into a group of several series; call split_tagged first"
        )
    unit_code = header.time_unit
    _args.check_stored_time_unit(time_unit, unit_code)
    effort_policy = _compress.EFFORTS[check_effort(effort)]

    fixed_block_len: int | None
    preferred_size: int
    preferred_durations: np.ndarray | None
    max_block_len: int
    if isinstance(block_sizing, TimeBlockSizing):
        fixed_block_len = None
        preferred_size = int(block_sizing.preferred_size)
        preferred_durations = np.array(
            sorted(
                {
                    _sizing._to_pos_duration_ticks(d, unit_code, "preferred_durations")
                    for d in block_sizing.preferred_durations
                }
            ),
            dtype=np.int64,
        )
        max_block_len = int(block_sizing.max_block_len)
    else:
        _args.fixed_sizes(0, block_sizing)
        fixed_block_len = int(block_sizing)
        preferred_size = 0
        preferred_durations = None
        max_block_len = _format.MAX_BLOCK_LEN

    new_vals = _args.as_series(samples, allow_empty=True)
    new_ticks, _ = _args.as_ticks(times, None, stored_unit=unit_code)
    if new_ticks.shape != (new_vals.shape[0],):
        raise ValueError(
            f"times must be 1-D with one entry per sample ({new_vals.shape[0]}), "
            f"got shape {new_ticks.shape}"
        )
    if new_vals.shape[0] > 0 and params.time_error > 0:
        raise ValueError("upsert stores new times exactly: params.time_error must be 0")

    start_tick = (
        None
        if start_time is None
        else _args.to_ticks(start_time, unit_code, "start_time")
    )
    end_tick = (
        None if end_time is None else _args.to_ticks(end_time, unit_code, "end_time")
    )
    ranges = (
        np.empty((0, 2), np.int64)
        if delete_ranges is None
        else _args.to_ranges(delete_ranges, unit_code)
    )

    out_payload, out_indices, block_min, block_max, block_mean, starts = (
        _compress._rust.upsert_group(
            payload,
            np.ascontiguousarray(new_vals, np.float64),
            np.ascontiguousarray(new_ticks, np.int64),
            np.ascontiguousarray(ranges, np.int64).ravel(),
            start_tick,
            end_tick,
            fixed_block_len,
            preferred_size,
            preferred_durations,
            max_block_len,
            *kernel_args(params, absolute_tolerance),
            effort_policy.layout,
            effort_policy.flush,
            list(effort_policy.zstd_levels),
        )
    )
    start_times = None if starts is None else starts.view(time_dtype(unit_code))
    return UpdatedGroup(
        out_payload, out_indices, block_min, block_max, block_mean, start_times
    )
