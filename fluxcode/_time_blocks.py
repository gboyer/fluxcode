# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Garry Boyer
"""Fixed-duration time-partitioned block groups: thin wrappers for ``fluxcode_rs``."""

from collections.abc import Iterable

import numpy as np
import numpy.typing as npt

from . import _args, _compress, _format, _group
from ._args import DurationLike, RangesLike, TimeLike
from ._types import (
    DEFAULT_EFFORT,
    EncodedGroup,
    Params,
    UpdatedGroup,
    check_effort,
)


def encode_time_blocks(
    samples: npt.ArrayLike,
    times: npt.ArrayLike,
    params: Params,
    start_time: TimeLike,
    block_duration: DurationLike,
    time_unit: str | None,
    tag: str | None = None,
    *,
    end_time: TimeLike | None = None,
    absolute_tolerance: float = 0.0,
    effort: int = DEFAULT_EFFORT,
) -> EncodedGroup:
    """Encodes a timed series into fixed-duration blocks within a single block group,
    tagged when ``tag`` is given.
    """
    series_arr = _args.as_series(samples, allow_empty=True)
    ticks, unit_code = _args.series_ticks(times, time_unit, series_arr.shape[0])
    assert ticks is not None
    start = _args.to_ticks(start_time, unit_code, "start_time")
    duration = _args.to_ticks(
        block_duration, unit_code, "block_duration", duration=True
    )
    if end_time is not None:
        end = _args.to_ticks(end_time, unit_code, "end_time")
        if end < start:
            raise ValueError("end_time must be >= start_time")
        if ticks.shape[0] and int(ticks.max()) >= end:
            raise ValueError("all sample times must be strictly before end_time")
    effort_policy = _compress.EFFORTS[check_effort(effort)]
    payload, block_min, block_max, block_mean, starts = (
        _compress._rust.encode_time_blocks(
            np.ascontiguousarray(series_arr, np.float64),
            np.ascontiguousarray(ticks, np.int64),
            start,
            duration,
            unit_code,
            float(params.time_error),
            *_group.kernel_args(params, absolute_tolerance),
            effort_policy.layout,
            effort_policy.flush,
            list(effort_policy.zstd_levels),
            tag,
        )
    )
    start_times = None if starts is None else starts.view(_group.time_dtype(unit_code))
    if tag is None:
        return EncodedGroup(payload, block_min, block_max, block_mean, start_times)
    counts = np.array([block_min.shape[0]], np.int64)
    return EncodedGroup(
        payload, block_min, block_max, block_mean, start_times, (tag,), counts
    )


def update_time_blocks(
    group: bytes,
    samples: npt.ArrayLike,
    times: npt.ArrayLike,
    params: Params,
    start_time: TimeLike,
    block_duration: DurationLike,
    delete_ranges: RangesLike | None,
    time_unit: str | None,
    *,
    end_time: TimeLike | None = None,
    absolute_tolerance: float = 0.0,
    effort: int = DEFAULT_EFFORT,
) -> UpdatedGroup:
    """Applies timestamp-keyed upserts and range deletions to a time-partitioned block
    group.
    """
    header = _format.unpack_header(group)
    if header.time_unit == 0:
        raise ValueError("the block group has no time axis: use update")
    series_samples, ticks, start, duration, ranges = _args.time_blocks_update(
        samples,
        times,
        start_time,
        block_duration,
        delete_ranges,
        time_unit,
        header.time_unit,
    )
    if end_time is not None:
        end = _args.to_ticks(end_time, header.time_unit, "end_time")
        if end < start:
            raise ValueError("end_time must be >= start_time")
        if ticks.shape[0] and int(ticks.max()) >= end:
            raise ValueError("all sample times must be strictly before end_time")
    effort_policy = _compress.EFFORTS[check_effort(effort)]
    payload, out_indices, block_min, block_max, block_mean, starts = (
        _compress._rust.update_time_blocks(
            group,
            np.ascontiguousarray(series_samples, np.float64),
            np.ascontiguousarray(ticks, np.int64),
            start,
            duration,
            np.ascontiguousarray(ranges, np.int64).ravel(),
            float(params.time_error),
            *_group.kernel_args(params, absolute_tolerance),
            effort_policy.layout,
            effort_policy.flush,
            list(effort_policy.zstd_levels),
        )
    )
    start_times = (
        None if starts is None else starts.view(_group.time_dtype(header.time_unit))
    )
    return UpdatedGroup(
        payload, out_indices, block_min, block_max, block_mean, start_times
    )


def replace_time_blocks(
    group: bytes,
    blocks: Iterable[int],
    samples: npt.ArrayLike,
    times: npt.ArrayLike,
    params: Params,
    start_time: TimeLike,
    block_duration: DurationLike,
    time_unit: str | None,
    *,
    end_time: TimeLike | None = None,
    absolute_tolerance: float = 0.0,
    effort: int = DEFAULT_EFFORT,
) -> UpdatedGroup:
    """Replaces whole declared blocks of a time-partitioned block group from source
    samples.
    """
    header = _format.unpack_header(group)
    if header.time_unit == 0:
        raise ValueError("the block group has no time axis: use update")
    indices = _args.block_list(blocks)
    series_samples, ticks, start, duration, _ = _args.time_blocks_update(
        samples,
        times,
        start_time,
        block_duration,
        None,
        time_unit,
        header.time_unit,
    )
    if end_time is not None:
        end = _args.to_ticks(end_time, header.time_unit, "end_time")
        if end < start:
            raise ValueError("end_time must be >= start_time")
        if ticks.shape[0] and int(ticks.max()) >= end:
            raise ValueError("all sample times must be strictly before end_time")
    effort_policy = _compress.EFFORTS[check_effort(effort)]
    payload, out_indices, block_min, block_max, block_mean, starts = (
        _compress._rust.replace_time_blocks(
            group,
            np.ascontiguousarray(indices, np.int64),
            np.ascontiguousarray(series_samples, np.float64),
            np.ascontiguousarray(ticks, np.int64),
            start,
            duration,
            float(params.time_error),
            *_group.kernel_args(params, absolute_tolerance),
            effort_policy.layout,
            effort_policy.flush,
            list(effort_policy.zstd_levels),
        )
    )
    start_times = (
        None if starts is None else starts.view(_group.time_dtype(header.time_unit))
    )
    return UpdatedGroup(
        payload, out_indices, block_min, block_max, block_mean, start_times
    )
