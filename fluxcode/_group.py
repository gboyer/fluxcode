# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Garry Boyer
"""Block-group orchestration: thin wrappers delegating encoding, decoding, and splicing
to ``fluxcode_rs``.
"""

from collections.abc import Mapping
from typing import cast

import numpy as np
import numpy.typing as npt

from . import _args, _compress, _format
from ._types import DecodedGroup, EncodedGroup, EncodedSeries, Params, UpdatedGroup


def kernel_args(params: Params) -> tuple[int, int, int, float, float, int, int, float]:
    """Converts ``Params`` into the positional scalar arguments expected by
    ``fluxcode_rs``.
    """
    return (
        params.min_quantize_bits,
        params.max_quantize_bits,
        sum(1 << order for order in params.diff_orders),
        float(params.noise_floor_sigma),
        float(params.target_bits_per_sample or 0.0),
        _format.GRIDS_LEVELS[params.grids],
        _format.tolerance_exponent(params.absolute_tolerance),
        _format.tolerance_step(params.absolute_tolerance),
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
) -> EncodedGroup:
    """Encodes blocks of samples (and optional ticks) into a compressed block group,
    tagged when ``tag`` is given.
    """
    _args.check_group_counts(block_sizes.shape[0], samples.shape[0], block_sizes)
    effort = _compress.EFFORTS[params.effort]
    payload, block_min, block_max, block_mean, starts = _compress._rust.encode_group(
        np.ascontiguousarray(samples, np.float64),
        np.ascontiguousarray(block_sizes, np.int64),
        None if ticks is None else np.ascontiguousarray(ticks, np.int64),
        time_unit,
        float(params.time_error),
        snap,
        *kernel_args(params),
        effort.layout,
        effort.flush,
        list(effort.zstd_levels),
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
) -> EncodedGroup:
    """Encodes several tagged series into one block group, stored in ``order``."""
    if not tags:
        raise ValueError("a tagged block group holds 1 to 65535 series, got 0")
    effort = _compress.EFFORTS[params.effort]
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
            *kernel_args(params),
            effort.layout,
            effort.flush,
            list(effort.zstd_levels),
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
) -> EncodedSeries:
    """Encodes an arbitrary-length series as a sequence of fixed-size compressed block
    groups.
    """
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
) -> UpdatedGroup:
    """Validates block-update arguments and splices replacement/appended blocks into
    ``group``.
    """
    header = _format.unpack_header(group)
    _args.check_stored_time_unit(time_unit, header.time_unit)
    indices, samples, sizes, ticks = _args.update_blocks(
        blocks, times, header.time_unit
    )
    effort = _compress.EFFORTS[params.effort]
    payload, out_indices, block_min, block_max, block_mean, starts = (
        _compress._rust.update_group(
            group,
            np.ascontiguousarray(indices, np.int64),
            np.ascontiguousarray(samples, np.float64),
            np.ascontiguousarray(sizes, np.int64),
            None if ticks is None else np.ascontiguousarray(ticks, np.int64),
            float(params.time_error),
            *kernel_args(params),
            effort.layout,
            effort.flush,
            list(effort.zstd_levels),
        )
    )
    start_times = None if starts is None else starts.view(time_dtype(header.time_unit))
    return UpdatedGroup(
        payload, out_indices, block_min, block_max, block_mean, start_times
    )
