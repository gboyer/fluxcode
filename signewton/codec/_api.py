# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Garry Boyer
"""Public API for signewton.codec encoding, decoding, and updating time series.

Provides entry points for compressing float64 arrays, optionally with their timestamps,
into independent, self-describing block groups (storage rows) and decompressing them
back. Encoding also returns per-block summary statistics (min, max, mean, and block
start timestamps when timed), which decoding doesn't need.

Blocks can have any size from 0 to 65,535 samples. Three ways to divide a series into
them:

- encode_group / encode: fixed-size blocks of dense, regularly sampled data (the last
  block may be short).
- encode_blocks: explicit block sizes (pairs with ``time_block_sizes`` for epoch-aligned
  automatic time blocks).
- encode_tagged: pack multiple tagged timed series (``SeriesInput``) into a single
  block group with automatic epoch-aligned ``TimeBlockSizing`` or explicit block sizes,
  decoded via ``DecodedGroup.series()`` or demuxed losslessly via ``split_tagged``.

The functions come in four groups: encoding, decoding, updating (``update``,
``upsert``), and lossless container operations (``split_tagged``, ``concat``). They
validate their arguments and call _group (groups and blocks).
"""

from collections.abc import Iterable, Mapping, Sequence
from typing import Literal

import numpy as np
import numpy.typing as npt

from . import _args, _group, _sizing
from ._args import RangesLike, TimeLike
from ._sizing import (
    DEFAULT_TIME_BLOCK_SIZING,
    TimeBlockSizing,
)
from ._types import (
    DEFAULT_EFFORT,
    DEFAULT_PARAMS,
    DecodedGroup,
    EncodedGroup,
    EncodedSeries,
    Params,
    SeriesInput,
    TimeUnit,
    UpdatedGroup,
)

# ======================================================================================
# Encoding
# ======================================================================================


def encode_group(
    samples: npt.ArrayLike,
    params: Params = DEFAULT_PARAMS,
    *,
    block_len: int,
    times: npt.ArrayLike | None = None,
    time_unit: TimeUnit | None = None,
    tag: str | None = None,
    absolute_tolerance: float = 0.0,
    effort: int = DEFAULT_EFFORT,
) -> EncodedGroup:
    """Encodes a time series into a single compressed block group (one storage row).

    Divides samples into blocks of block_len samples; the last block holds the rest and
    may be short. The block group records every block's size and its sample count, so
    decode_group needs nothing else. Non-finite values (NaN, +inf, -inf) are encoded
    exactly (canonical quiet NaN).

    With times, the block group also stores the samples' timestamps exactly, or with
    params.time_error rounded to within that share of their block's interval: naive (no
    time zone; UTC is recommended, since local time can repeat or skip), non-decreasing,
    and without NaT. Equal consecutive timestamps are allowed.

    Args:
        samples: 1D array-like of float64 samples.
        params: Encoder configuration parameters.
        block_len: Samples per block, 1 to 65,535.
        times: Optional timestamps, one per sample: a datetime64[s|ms|us|ns] array (the
            unit is taken from the dtype), or integer ticks with time_unit.
        time_unit: Unit of integer times ('s', 'ms', 'us' or 'ns'); must be None for
            datetime64 times.
        tag: Optional series tag (1 to 255 UTF-8 bytes, no NUL) to store a 1-series
            tagged group whose tag is preserved across updates.
        absolute_tolerance: Acceptable absolute error in the series' physical units
            (default 0.0, meaning none).
        effort: Compression effort from MIN_EFFORT (1, fastest) to MAX_EFFORT (9,
            smallest); never changes decoded values.

    Returns:
        ``EncodedGroup`` containing:
            payload: Self-describing block group bytes.
            block_min: 1D float64 array of minimum finite values per block.
            block_max: 1D float64 array of maximum finite values per block.
            block_mean: 1D float64 array of finite means per block.
            block_start_times: 1D datetime64 array of each block's first timestamp
                (NaT for empty blocks), or None when encoded without times.
            tags: ``(tag,)`` when ``tag`` is set, else None.
            series_block_counts: 1-element int64 array ``[num_blocks]`` when ``tag`` is
                set, else None.
            Blocks containing only non-finite samples receive NaN for min, max, and
            mean. These summary statistics come free with encoding; decoding doesn't use
            them. They are of the given samples: decoded values can be up to half a step
            away, the minimum included.

    Raises:
        ValueError: If samples is empty or needs more than 65,535 blocks or 2^26
            samples, or the times are invalid (see above) or don't match samples in
            length.
    """
    series_arr = _args.as_series(samples)
    sizes = _args.fixed_sizes(series_arr.shape[0], block_len)
    ticks, time_unit_code = _args.series_ticks(times, time_unit, series_arr.shape[0])
    return _group.encode(
        series_arr,
        sizes,
        params,
        ticks,
        time_unit_code,
        tag=tag,
        absolute_tolerance=absolute_tolerance,
        effort=effort,
    )


def encode_blocks(
    samples: npt.ArrayLike,
    block_sizes: npt.ArrayLike,
    params: Params = DEFAULT_PARAMS,
    *,
    times: npt.ArrayLike | None = None,
    time_unit: TimeUnit | None = None,
    tag: str | None = None,
    absolute_tolerance: float = 0.0,
    effort: int = DEFAULT_EFFORT,
) -> EncodedGroup:
    """Encodes a series divided into blocks of the given sizes into a single group.

    The blocks are given as one flat array of samples and the size of each block (as in
    Arrow list arrays): block b holds samples[offsets[b]:offsets[b + 1]], with offsets
    the cumulative sum of block_sizes from 0. Blocks of a list of arrays are
    encode_blocks(np.concatenate(blocks), [len(b) for b in blocks]).

    Each block can hold 0 to 65,535 samples. An empty block stores nothing and gets NaN
    statistics (and NaT start time if timed). A block of at most 8 samples is stored at
    the finest step (max_quantize_bits), so decimal data in it stays exact.

    Args:
        samples: 1D array-like of float64 samples, block after block.
        block_sizes: 1D integer array-like of each block's sample count; they must add
            up to len(samples).
        params: Encoder configuration parameters.
        times: Optional timestamps, one per sample (see encode_group).
        time_unit: Unit of integer times (see encode_group).
        tag: Optional series tag (1 to 255 UTF-8 bytes, no NUL) to store a 1-series
            tagged group whose tag is preserved across updates.
        absolute_tolerance: Acceptable absolute error in the series' physical units.
        effort: Compression effort from MIN_EFFORT (1) to MAX_EFFORT (9).

    Returns:
        ``EncodedGroup`` with payload, per-block min/max/mean, optional
        block_start_times, and optional ``tags`` / ``series_block_counts`` (see
        encode_group).

    Raises:
        ValueError: If a block size is out of range, the sizes don't add up to
            len(samples), the block group would hold more than 65,535 blocks or 2^26
            samples, or the times are invalid or don't match samples in length.
    """
    series_arr = _args.as_series(samples, allow_empty=True)
    sizes = _args.as_block_sizes(block_sizes)
    if int(sizes.sum()) != series_arr.shape[0]:
        raise ValueError(
            f"block_sizes add up to {int(sizes.sum())}, "
            f"not the {series_arr.shape[0]} samples of input"
        )
    ticks, time_unit_code = _args.series_ticks(times, time_unit, series_arr.shape[0])
    return _group.encode(
        series_arr,
        sizes,
        params,
        ticks,
        time_unit_code,
        tag=tag,
        absolute_tolerance=absolute_tolerance,
        effort=effort,
    )


def encode_tagged(
    series: Mapping[str, SeriesInput],
    params: Params = DEFAULT_PARAMS,
    *,
    block_sizing: int | TimeBlockSizing = DEFAULT_TIME_BLOCK_SIZING,
    time_unit: TimeUnit | None = None,
    effort: int = DEFAULT_EFFORT,
    order: Literal["shape", "tag", "input"] = "shape",
) -> EncodedGroup:
    """Encodes several tagged timed series into one block group.

    Each entry maps a unique tag to a ``SeriesInput`` holding its samples, timestamps,
    optional explicit ``block_sizes``, and optional per-series ``absolute_tolerance``.
    Series without explicit ``block_sizes`` are divided using ``block_sizing``: either
    a ``TimeBlockSizing`` (default: epoch-aligned durations targeting ~1,000 samples)
    or a fixed integer ``block_len``.

    The group stores every tag; ``decode_group`` returns them via
    ``DecodedGroup.series()``. Series are stored in ``order``: ``"shape"`` (by residual
    width, the default), ``"tag"`` (bytewise by tag), or ``"input"`` (caller order).

    Args:
        series: Tag -> ``SeriesInput``. Tags are unique, 1 to 255 UTF-8 bytes, without
            NUL. All series must have timestamps in the same time unit.
        params: Scale-free encoder configuration parameters shared across the group.
        block_sizing: Fallback block sizing for series without explicit
            ``block_sizes``: a ``TimeBlockSizing`` or a fixed integer ``block_len``.
        time_unit: Unit of integer times (see encode_group).
        effort: Compression effort from MIN_EFFORT (1) to MAX_EFFORT (9).
        order: Storage order of the series (``"shape"``, ``"tag"``, or ``"input"``).

    Returns:
        ``EncodedGroup`` with per-block statistics in stored block order, and the
        stored ``tags`` and ``series_block_counts``.
    """
    if not isinstance(block_sizing, TimeBlockSizing):
        _args.fixed_sizes(0, block_sizing)
    tags = list(series)
    arrays, sizes_list, ticks_list, tolerances = [], [], [], []
    unit_code: int | None = None
    for tag in tags:
        item = series[tag]
        if not isinstance(item, SeriesInput):
            raise TypeError(
                f"series[{tag!r}] must be a SeriesInput, got {type(item).__name__}"
            )
        if item.times is None:
            raise ValueError(f"series {tag!r}: times is required for encode_tagged")
        arr = _args.as_series(item.values, allow_empty=True)
        ticks, code = _args.series_ticks(item.times, time_unit, arr.shape[0])
        assert ticks is not None
        if unit_code is not None and code != unit_code:
            raise ValueError("all series must have times of the same unit")
        unit_code = code
        if item.block_sizes is not None:
            sizes = _args.as_block_sizes(item.block_sizes)
            if int(sizes.sum()) != arr.shape[0]:
                raise ValueError(
                    f"series {tag!r}: block_sizes don't add up to its samples"
                )
        elif isinstance(block_sizing, TimeBlockSizing):
            sizes = _sizing.ticks_to_block_sizes(ticks, code, block_sizing)
        else:
            sizes = (
                np.empty(0, np.int64)
                if arr.shape[0] == 0
                else _args.fixed_sizes(arr.shape[0], block_sizing)
            )
        arrays.append(arr)
        sizes_list.append(sizes)
        ticks_list.append(ticks)
        tolerances.append(item.absolute_tolerance)
    return _group.encode_tagged(
        tags,
        arrays,
        sizes_list,
        params,
        ticks_list,
        unit_code or 0,
        order,
        tolerances=tolerances,
        effort=effort,
    )


def encode(
    samples: npt.ArrayLike,
    params: Params = DEFAULT_PARAMS,
    *,
    block_len: int,
    blocks_per_group: int,
    times: npt.ArrayLike | None = None,
    time_unit: TimeUnit | None = None,
    absolute_tolerance: float = 0.0,
    effort: int = DEFAULT_EFFORT,
) -> EncodedSeries:
    """Encodes an arbitrary-length series into a sequence of compressed block groups.

    Partitions the input series (and its times, if given) into chunks of
    blocks_per_group blocks of block_len samples and encodes each chunk as an
    independent block group via encode_group.

    Args:
        samples: 1D array-like of float64 samples.
        params: Encoder configuration parameters.
        block_len: Samples per block, 1 to 65,535.
        blocks_per_group: Blocks per block group (the last block group may hold fewer),
            at least 1.
        times: Optional timestamps, one per sample (see encode_group).
        time_unit: Unit of integer times (see encode_group).
        absolute_tolerance: Acceptable absolute error in the series' physical units.
        effort: Compression effort from MIN_EFFORT (1) to MAX_EFFORT (9).

    Returns:
        ``EncodedSeries`` holding ``groups: list[EncodedGroup]``, with flattening
        properties ``payloads``, ``block_min``, ``block_max``, ``block_mean``, and
        ``block_start_times``.

    Raises:
        ValueError: If samples is empty, a block group would be too large, or the times
            are invalid or don't match samples in length.
    """
    series_arr = _args.as_series(samples)
    _args.check_chunking(block_len, blocks_per_group)
    ticks, time_unit_code = _args.series_ticks(times, time_unit, series_arr.shape[0])
    return _group.encode_series(
        series_arr,
        block_len,
        blocks_per_group,
        ticks,
        time_unit_code,
        params,
        absolute_tolerance=absolute_tolerance,
        effort=effort,
    )


# ======================================================================================
# Decoding
# ======================================================================================


def decode_group(payload: bytes) -> DecodedGroup:
    """Decodes a single self-describing block group into samples, times and sizes.

    Args:
        payload: Block group bytes, as returned by any encode or update function.

    Returns:
        ``DecodedGroup`` containing:
            values: Reconstructed 1D float64 array of the block group's samples.
            times: 1D datetime64 array of the same length, in the unit the times were
                encoded with; None if the block group was encoded without times.
            block_sizes: 1D int64 array of each block's sample count.

    Raises:
        ValueError: If the header or body is invalid or out of range.
        zstandard.ZstdError: If the zstd frame is corrupt.
    """
    return _group.decode(payload)


def decode(groups: Sequence[bytes] | EncodedSeries) -> list[DecodedGroup]:
    """Decodes multiple independent block groups into their samples and timestamps.

    Args:
        groups: ``EncodedSeries`` or sequence of compressed block group byte payloads.

    Returns:
        List of ``DecodedGroup`` results, one per block group.

    Raises:
        ValueError: If any block group's header or body is invalid (see decode_group).
        zstandard.ZstdError: If any block group's zstd frame is corrupt.
    """
    payloads = groups.payloads if isinstance(groups, EncodedSeries) else groups
    return [_group.decode(payload) for payload in payloads]


# ======================================================================================
# Updating
# ======================================================================================


def update(
    payload: bytes,
    blocks: Mapping[int, npt.ArrayLike],
    params: Params = DEFAULT_PARAMS,
    *,
    times: Mapping[int, npt.ArrayLike] | None = None,
    time_unit: TimeUnit | None = None,
    absolute_tolerance: float = 0.0,
    effort: int = DEFAULT_EFFORT,
) -> UpdatedGroup:
    """Replaces or appends whole blocks within an existing block group.

    Untouched blocks are carried over exactly (values, non-finite values and times),
    without being decoded or re-quantized. A new block can have any size (0 to 65,535),
    whatever the size of the block it replaces. Blocks past the block group's end are
    appended; any it skips are appended empty.

    Args:
        payload: Existing block group bytes.
        blocks: The new blocks by index: replacing a block (0 to num_blocks - 1) or
            appending one (num_blocks or more), each a 1D array-like of float64 samples.
        params: Encoder configuration parameters.
        times: The new blocks' timestamps by the same indices, each with one per sample:
            required if and only if the block group has a time axis. datetime64 in the
            block group's time unit, or integer ticks in it. The updated block group's
            times must be non-decreasing throughout.
        time_unit: Optional: the block group's time unit, checked if given.
        absolute_tolerance: Acceptable absolute error in the series' physical units.
        effort: Compression effort from MIN_EFFORT (1) to MAX_EFFORT (9).

    Returns:
        ``UpdatedGroup`` with the new payload and the re-encoded blocks (the keys of
        blocks, and any empty blocks appended to fill a gap) in increasing order with
        their statistics and optional start times.

    Raises:
        ValueError: If block group is corrupt, an index is negative, a block is not 1-D
            or too large, the block group would be too large, time_unit isn't the block
            group's, or times are missing, unexpected, mis-keyed, mis-shaped or out of
            order.
        zstandard.ZstdError: If the zstd frame is corrupt.
    """
    return _group.update(
        payload,
        blocks,
        params,
        times,
        time_unit,
        absolute_tolerance=absolute_tolerance,
        effort=effort,
    )


def upsert(
    payload: bytes,
    samples: npt.ArrayLike,
    times: npt.ArrayLike,
    params: Params = DEFAULT_PARAMS,
    *,
    delete_ranges: RangesLike | None = None,
    start_time: TimeLike | None = None,
    end_time: TimeLike | None = None,
    block_sizing: int | TimeBlockSizing = DEFAULT_TIME_BLOCK_SIZING,
    time_unit: TimeUnit | None = None,
    absolute_tolerance: float = 0.0,
    effort: int = DEFAULT_EFFORT,
) -> UpdatedGroup:
    """Upserts samples into, and deletes time ranges from, any timed single-series (or
    untagged) block group while carrying untouched blocks over losslessly.

    Runs in a single Rust pass: untouched blocks whose ``[first_t, last_t]`` interval
    does not intersect ``delete_ranges`` or incoming ``times`` are copied verbatim at
    the byte level without decoding or re-quantizing, while touched regions are
    re-encoded and sized with ``block_sizing``.

    To replace shifted or jittered timestamps cleanly without interleaving old and new
    samples, pass ``delete_ranges=signewton.codec.contiguous_ranges(times, ...)``.

    Args:
        payload: Existing single-series or untagged block group bytes with a time axis.
        samples: 1D array-like of float64 samples (may be empty for deletion only).
        times: Their non-decreasing timestamps in the group's time unit.
        params: Scale-free encoder configuration parameters (``time_error`` must be 0
            when new samples are given).
        delete_ranges: Optional half-open ``[start, end)`` time ranges deleted before
            inserting ``samples``.
        start_time: Optional inclusive lower bound on incoming ``times``.
        end_time: Optional exclusive upper bound on incoming ``times``.
        block_sizing: Block sizing for re-encoded/inserted regions (``TimeBlockSizing``
            or fixed integer ``block_len``).
        time_unit: Optional time unit, checked against the group's stored unit.
        absolute_tolerance: Acceptable absolute error in the series' physical units.
        effort: Compression effort from MIN_EFFORT (1) to MAX_EFFORT (9).

    Returns:
        ``UpdatedGroup`` with the new payload and per-block summary statistics
        (``indices``, ``block_min``, ``block_max``, ``block_mean``,
        ``block_start_times``) for the newly encoded blocks in the output group.
    """
    return _group.upsert(
        payload,
        samples,
        times,
        params,
        delete_ranges=delete_ranges,
        start_time=start_time,
        end_time=end_time,
        block_sizing=block_sizing,
        time_unit=time_unit,
        absolute_tolerance=absolute_tolerance,
        effort=effort,
    )


# ======================================================================================
# Lossless container operations (demux & concatenation)
# ======================================================================================


def split_tagged(
    payload: bytes,
    tags: Iterable[str] | None = None,
    *,
    effort: int = DEFAULT_EFFORT,
    keep_tag: bool = True,
) -> dict[str, bytes]:
    """Losslessly demultiplexes a tagged block group into per-tag standalone payloads.

    Decompresses the zstd frame once and copies each requested series' already-encoded
    block columns verbatim into its own zstd frame—zero float64 decoding and zero
    re-quantization.

    Args:
        payload: Tagged block group bytes (as returned by ``encode_tagged`` or any
            single-series encoder with ``tag=...``).
        tags: Optional subset of tags to extract; if None, all tags in the group are
            extracted in stored order.
        effort: Compression effort for the output zstd frames (1..9).
        keep_tag: If True (default), each output is a 1-series tagged group preserving
            its tag; if False, outputs are untagged groups.

    Returns:
        Dict mapping ``tag -> compressed block group bytes``.
    """
    return _group.split_tagged(payload, tags, effort=effort, keep_tag=keep_tag)


def concat(
    payloads: Sequence[bytes | bytearray | memoryview],
    *,
    effort: int = DEFAULT_EFFORT,
) -> bytes:
    """Losslessly concatenates one or more non-overlapping single-series (or untagged)
    block groups into a single block group without re-quantizing.

    All inputs must share the same time unit and tag (or all be untagged). When timed,
    timestamps must be non-decreasing across group boundaries (no overlap); note that
    when ``params.time_error > 0`` was used, timestamp rounding near a boundary can
    occasionally push a group's last tick past the next group's first tick, in which
    case ``concat`` raises ``ValueError`` and ``upsert`` should be used instead.

    Args:
        payloads: Non-empty sequence of compressed single-series (or untagged) payloads
            (``bytes``, ``bytearray``, or ``memoryview``).
        effort: Compression effort for the combined zstd frame (1..9).

    Returns:
        Combined compressed block group bytes.
    """
    return _group.concat(payloads, effort=effort)
