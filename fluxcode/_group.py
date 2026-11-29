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
            params.min_quantize_bits,
            params.max_quantize_bits,
            sum(1 << order_k for order_k in params.diff_orders),
            float(params.noise_floor_sigma),
            float(params.target_bits_per_sample or 0.0),
            _format.GRIDS_LEVELS[params.grids],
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
    payloads: Sequence[bytes],
    *,
    effort: int = DEFAULT_EFFORT,
) -> bytes:
    """Losslessly concatenates one or more non-overlapping single-series (or untagged)
    block groups into a single block group without re-quantizing.
    """
    effort_policy = _compress.EFFORTS[check_effort(effort)]
    return _compress._rust.concat_groups(
        list(payloads),
        effort_policy.layout,
        effort_policy.flush,
        list(effort_policy.zstd_levels),
    )


def _in_ranges(ticks: np.ndarray, ranges: np.ndarray) -> np.ndarray:
    """Returns a boolean mask of ``ticks`` falling inside any half-open ``[r0, r1)``."""
    mask = np.zeros(ticks.shape[0], dtype=np.bool_)
    if not ticks.shape[0] or not ranges.shape[0]:
        return mask
    for r0, r1 in ranges.tolist():
        lo = int(np.searchsorted(ticks, r0, side="left"))
        hi = int(np.searchsorted(ticks, r1, side="left"))
        if lo < hi:
            mask[lo:hi] = True
    return mask


def _size_for_upsert(
    ticks: np.ndarray, unit_code: int, block_sizing: int | TimeBlockSizing
) -> np.ndarray:
    if ticks.shape[0] == 0:
        return np.empty(0, np.int64)
    if isinstance(block_sizing, TimeBlockSizing):
        return _sizing.ticks_to_block_sizes(ticks, unit_code, block_sizing)
    return _args.fixed_sizes(ticks.shape[0], block_sizing)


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
) -> bytes:
    """Upserts samples into, and deletes time ranges from, any timed single-series (or
    untagged) block group while carrying untouched blocks over losslessly without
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
    tol = check_absolute_tolerance(absolute_tolerance)
    if not isinstance(block_sizing, TimeBlockSizing):
        _args.fixed_sizes(0, block_sizing)

    new_vals = _args.as_series(samples, allow_empty=True)
    new_ticks, _ = _args.as_ticks(times, None, stored_unit=unit_code)
    if new_ticks.shape != (new_vals.shape[0],):
        raise ValueError(
            f"times must be 1-D with one entry per sample ({new_vals.shape[0]}), "
            f"got shape {new_ticks.shape}"
        )
    if new_ticks.shape[0] > 1:
        bad = np.flatnonzero(new_ticks[1:] < new_ticks[:-1])
        if bad.shape[0]:
            raise _args.decrease_error(new_ticks, int(bad[0]) + 1)
    if new_ticks.shape[0] and int(new_ticks[0]) == _format.INT64_MIN:
        raise ValueError("times contain NaT")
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
    if start_tick is not None and end_tick is not None and end_tick < start_tick:
        raise ValueError("end_time must be >= start_time")
    if start_tick is not None and new_ticks.shape[0] and int(new_ticks[0]) < start_tick:
        raise ValueError("all sample times must be at or after start_time")
    if end_tick is not None and new_ticks.shape[0] and int(new_ticks[-1]) >= end_tick:
        raise ValueError("all sample times must be strictly before end_time")

    ranges = (
        np.empty((0, 2), np.int64)
        if delete_ranges is None
        else _args.to_ranges(delete_ranges, unit_code)
    )
    if new_vals.shape[0] == 0 and ranges.shape[0] == 0:
        return payload

    old = decode(payload)
    assert old.times is not None
    tag = old.tags[0] if old.tags is not None else None

    old_vals = old.values
    old_ticks = old.times.view(np.int64)
    old_sizes = old.block_sizes
    num_blocks = int(old_sizes.shape[0])
    offsets = np.empty(num_blocks + 1, np.int64)
    offsets[0] = 0
    np.cumsum(old_sizes, out=offsets[1:])

    # Determine which existing blocks are touched by delete_ranges or new_ticks.
    touched = np.zeros(num_blocks, dtype=np.bool_)
    b_start = np.zeros(num_blocks, dtype=np.int64)
    b_end = np.zeros(num_blocks, dtype=np.int64)
    ranges_list = ranges.tolist()
    for b in range(num_blocks):
        sz = int(old_sizes[b])
        if sz == 0:
            continue
        s0, s1 = int(offsets[b]), int(offsets[b + 1])
        first_t, last_t = int(old_ticks[s0]), int(old_ticks[s1 - 1])
        b_start[b] = first_t
        b_end[b] = last_t
        # Overlaps any delete range [r0, r1)?
        for r0, r1 in ranges_list:
            if r0 <= last_t and r1 > first_t:
                touched[b] = True
                break
        if not touched[b] and new_ticks.shape[0]:
            lo = int(np.searchsorted(new_ticks, first_t, side="left"))
            hi = int(np.searchsorted(new_ticks, last_t, side="right"))
            if lo < hi:
                touched[b] = True

    if not np.any(touched) and new_ticks.shape[0] == 0:
        return payload

    pieces: list[bytes] = []
    dirty_vals: list[np.ndarray] = []
    dirty_ticks: list[np.ndarray] = []
    new_pos = 0
    n_new = int(new_ticks.shape[0])

    def _flush_dirty(up_to_pos: int) -> None:
        nonlocal new_pos
        if up_to_pos > new_pos:
            dirty_vals.append(new_vals[new_pos:up_to_pos])
            dirty_ticks.append(new_ticks[new_pos:up_to_pos])
            new_pos = up_to_pos
        if not dirty_vals:
            return
        mv = np.concatenate(dirty_vals)
        mt = np.concatenate(dirty_ticks)
        dirty_vals.clear()
        dirty_ticks.clear()
        if mt.shape[0] == 0:
            return
        order = np.argsort(mt, kind="mergesort")
        mv = mv[order]
        mt = mt[order]
        sizes = _size_for_upsert(mt, unit_code, block_sizing)
        enc = encode(
            mv,
            sizes,
            params,
            mt,
            unit_code,
            snap=False,
            tag=tag,
            absolute_tolerance=tol,
            effort=effort,
        )
        pieces.append(enc.payload)

    b = 0
    while b < num_blocks:
        if touched[b]:
            s0, s1 = int(offsets[b]), int(offsets[b + 1])
            bt = old_ticks[s0:s1]
            bv = old_vals[s0:s1]
            drop = _in_ranges(bt, ranges)
            if n_new:
                drop |= np.isin(bt, new_ticks)
            keep = ~drop
            if np.any(keep):
                dirty_vals.append(bv[keep])
                dirty_ticks.append(bt[keep])
            # Also consume any new samples up to b_end[b] into the dirty buffer.
            if n_new and int(old_sizes[b]) > 0:
                hi = int(np.searchsorted(new_ticks, int(b_end[b]), side="right"))
                if hi > new_pos:
                    dirty_vals.append(new_vals[new_pos:hi])
                    dirty_ticks.append(new_ticks[new_pos:hi])
                    new_pos = hi
            b += 1
            continue

        # Untouched block b: flush any dirty data (and any new samples strictly before
        # this block's first timestamp).
        if int(old_sizes[b]) > 0 and n_new:
            before_pos = int(np.searchsorted(new_ticks, int(b_start[b]), side="left"))
        else:
            before_pos = new_pos
        _flush_dirty(before_pos)

        # Extend the untouched run [b..run_end) as long as blocks are untouched and no
        # new samples fall strictly inside the gap before the next untouched block.
        run_end = b + 1
        while run_end < num_blocks and not touched[run_end]:
            if (
                int(old_sizes[run_end]) > 0
                and new_pos < n_new
                and int(new_ticks[new_pos]) < int(b_start[run_end])
            ):
                break
            run_end += 1

        # Slice [b..run_end) losslessly without re-quantizing!
        pieces.append(
            _compress._rust.slice_group_blocks(
                payload,
                b,
                run_end,
                effort_policy.layout,
                effort_policy.flush,
                list(effort_policy.zstd_levels),
            )
        )
        b = run_end

    # Flush any remaining dirty survivors and trailing new samples.
    _flush_dirty(n_new)

    if not pieces:
        return encode(
            np.empty(0, np.float64),
            np.empty(0, np.int64),
            params,
            np.empty(0, np.int64),
            unit_code,
            snap=False,
            tag=tag,
            absolute_tolerance=tol,
            effort=effort,
        ).payload
    if len(pieces) == 1:
        return pieces[0]
    return concat(pieces, effort=effort)
