# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Garry Boyer
"""Epoch-aligned automatic time-block sizing and contiguous-range helpers."""

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from . import _args, _format
from ._args import DurationLike
from ._types import TimeUnit, is_int

DEFAULT_PREFERRED_DURATIONS: tuple[np.timedelta64, ...] = (
    np.timedelta64(1, "s"),
    np.timedelta64(5, "s"),
    np.timedelta64(15, "s"),
    np.timedelta64(1, "m"),
    np.timedelta64(5, "m"),
    np.timedelta64(15, "m"),
    np.timedelta64(1, "h"),
    np.timedelta64(6, "h"),
    np.timedelta64(1, "D"),
)
"""Default epoch-aligned duration ladder for ``TimeBlockSizing``."""


@dataclass(frozen=True)
class TimeBlockSizing:
    """Configuration for epoch-aligned automatic time-block sizing.

    Picks a single epoch-aligned duration ``D`` from ``preferred_durations`` whose
    non-empty buckets have a median sample count closest (by log-ratio distance
    ``|log(median / preferred_size)|``) to ``preferred_size``, subject to every bucket
    having at most ``max_block_len`` samples. If even the smallest preferred duration
    has a burst bucket exceeding ``max_block_len``, that smallest duration is subdivided
    by powers of 2 in time (``D // 2^k``) until every bucket fits (falling back to
    fixed-size splits only if more than ``max_block_len`` samples share an identical
    timestamp).

    Attributes:
        preferred_size: Target sample count per block (default 1000).
        preferred_durations: Non-empty sequence of candidate durations (``timedelta64``,
            ``datetime.timedelta``, or positive integer ticks).
        max_block_len: Maximum samples allowed per block (1 to 65,535).
    """

    preferred_size: int = 1000
    preferred_durations: Sequence[DurationLike] = DEFAULT_PREFERRED_DURATIONS
    max_block_len: int = _format.MAX_BLOCK_LEN

    def __post_init__(self) -> None:
        if not (is_int(self.preferred_size) and self.preferred_size >= 1):
            raise ValueError(
                f"preferred_size must be a positive integer, got {self.preferred_size!r}"
            )
        if not (
            is_int(self.max_block_len)
            and 1 <= self.max_block_len <= _format.MAX_BLOCK_LEN
        ):
            raise ValueError(
                f"max_block_len must be an integer from 1 to {_format.MAX_BLOCK_LEN}, "
                f"got {self.max_block_len!r}"
            )
        if isinstance(self.preferred_durations, (str, bytes)):
            raise ValueError("preferred_durations must be a sequence of durations")
        durs = tuple(self.preferred_durations)
        if not durs:
            raise ValueError("preferred_durations must be non-empty")
        object.__setattr__(self, "preferred_durations", durs)


DEFAULT_TIME_BLOCK_SIZING: TimeBlockSizing = TimeBlockSizing()
"""Default ``TimeBlockSizing`` (target 1,000 samples on the standard duration ladder)."""


def _bucket_counts(ticks: np.ndarray, duration_ticks: int) -> np.ndarray:
    """Returns sample counts of non-empty Unix-epoch-aligned buckets of width
    ``duration_ticks`` for a non-empty, non-decreasing ``ticks`` array.
    """
    buckets = ticks // duration_ticks
    change = np.flatnonzero(buckets[1:] != buckets[:-1]) + 1
    starts = np.empty(change.shape[0] + 1, np.int64)
    starts[0] = 0
    starts[1:] = change
    ends = np.empty(change.shape[0] + 1, np.int64)
    ends[:-1] = change
    ends[-1] = ticks.shape[0]
    return ends - starts


def _split_oversized(counts: np.ndarray, max_block_len: int) -> np.ndarray:
    """Splits any bucket count > ``max_block_len`` into ``<= max_block_len`` pieces."""
    if int(counts.max()) <= max_block_len:
        return counts
    out: list[int] = []
    for c in counts.tolist():
        while c > max_block_len:
            out.append(max_block_len)
            c -= max_block_len
        if c:
            out.append(c)
    return np.array(out, np.int64)


def ticks_to_block_sizes(
    ticks: np.ndarray, unit_code: int, sizing: TimeBlockSizing
) -> np.ndarray:
    """Computes epoch-aligned block sizes for a validated 1D int64 ``ticks`` array."""
    n = ticks.shape[0]
    if n == 0:
        return np.empty(0, np.int64)
    if n > 1:
        bad = np.flatnonzero(ticks[1:] < ticks[:-1])
        if bad.shape[0]:
            raise _args.decrease_error(ticks, int(bad[0]) + 1)

    durations = sorted(
        {
            _args.to_ticks(d, unit_code, "preferred_durations", duration=True)
            for d in sizing.preferred_durations
        }
    )

    best_score = math.inf
    best_counts: np.ndarray | None = None
    target = float(sizing.preferred_size)
    max_len = int(sizing.max_block_len)

    for dur in durations:
        counts = _bucket_counts(ticks, dur)
        if int(counts.max()) > max_len:
            continue
        typical = float(np.median(counts))
        score = abs(math.log(typical / target))
        # Strict `<`: on ties (e.g. a short batch that fits inside one bucket for
        # multiple durations), keep the smallest duration.
        if score < best_score:
            best_score = score
            best_counts = counts

    if best_counts is not None:
        return best_counts

    # Even the smallest preferred duration exceeded max_block_len: subdivide by powers
    # of 2 in time so independent streams over the same burst align cleanly.
    dur = durations[0]
    counts = _bucket_counts(ticks, dur)
    while int(counts.max()) > max_len and dur >= 2:
        dur //= 2
        counts = _bucket_counts(ticks, dur)

    return _split_oversized(counts, max_len)


def time_block_sizes(
    times: npt.ArrayLike,
    sizing: TimeBlockSizing = DEFAULT_TIME_BLOCK_SIZING,
    *,
    time_unit: TimeUnit | None = None,
) -> np.ndarray:
    """Computes epoch-aligned block sizes for a timestamp array using ``sizing``.

    Args:
        times: 1D non-decreasing timestamps (``datetime64[s|ms|us|ns]``, or integer
            ticks with ``time_unit``).
        sizing: ``TimeBlockSizing`` configuration.
        time_unit: Unit of integer timestamps (``'s'``, ``'ms'``, ``'us'``, or ``'ns'``);
            must be None for ``datetime64`` times.

    Returns:
        1D int64 array of non-empty block sizes summing to ``len(times)``.
    """
    ticks, unit_code = _args.as_ticks(times, time_unit)
    return ticks_to_block_sizes(ticks, unit_code, sizing)


def _to_nonneg_duration_ticks(value: DurationLike, unit_code: int, name: str) -> int:
    """Converts a non-negative duration (including 0) into ticks in ``unit_code``."""
    if isinstance(value, np.timedelta64):
        if not np.isnat(value) and int(value.astype(np.int64)) == 0:
            return 0
        return _args.to_ticks(value, unit_code, name, duration=True)
    if isinstance(value, (int, np.integer)) and not isinstance(value, (bool, np.bool_)):
        if int(value) == 0:
            return 0
        return _args.to_ticks(value, unit_code, name, duration=True)
    if hasattr(value, "total_seconds") and getattr(value, "total_seconds")() == 0:
        return 0
    return _args.to_ticks(value, unit_code, name, duration=True)


def contiguous_ranges(
    times: npt.ArrayLike,
    *,
    max_gap: DurationLike | None = None,
    deadband: DurationLike | None = None,
    time_unit: TimeUnit | None = None,
) -> np.ndarray:
    """Finds contiguous time regions covered by ``times`` as half-open ``[start, end)``
    ranges, suitable for passing as ``delete_ranges`` to ``update_time_blocks`` or
    ``upsert``.

    Adjacent samples separated by more than ``max_gap`` start a new region. Each
    region's outer boundaries are padded by ``deadband`` on both sides (so shifted or
    jittered existing samples inside the backfill window are cleanly replaced instead
    of interleaved), and overlapping padded regions are merged.

    When ``max_gap`` or ``deadband`` is omitted, both are inferred from the median
    positive inter-sample interval ``dt`` of ``times``: ``max_gap = 2.5 * dt`` and
    ``deadband = 0.5 * dt``.

    Args:
        times: 1D non-decreasing timestamps (``datetime64[s|ms|us|ns]``, or integer
            ticks with ``time_unit``).
        max_gap: Optional maximum interval between consecutive samples in the same
            contiguous region.
        deadband: Optional non-negative padding applied to both edges of each region.
        time_unit: Unit of integer timestamps; must be None for ``datetime64`` times.

    Returns:
        2D ``datetime64`` array of shape ``(k, 2)`` containing disjoint, sorted
        ``[start, end)`` ranges in the timestamps' unit.
    """
    ticks, unit_code = _args.as_ticks(times, time_unit)
    dt_dtype = np.dtype(f"datetime64[{_format.TIME_UNIT_NAMES[unit_code]}]")
    n = ticks.shape[0]
    if n == 0:
        return np.empty((0, 2), dtype=dt_dtype)
    if n > 1:
        bad = np.flatnonzero(ticks[1:] < ticks[:-1])
        if bad.shape[0]:
            raise _args.decrease_error(ticks, int(bad[0]) + 1)

    diffs = np.diff(ticks) if n > 1 else np.empty(0, np.int64)
    pos = diffs[diffs > 0]
    cadence = int(np.median(pos)) if pos.shape[0] else 0

    if max_gap is not None:
        gap_ticks = _args.to_ticks(max_gap, unit_code, "max_gap", duration=True)
    else:
        gap_ticks = max(1, (5 * cadence) // 2) if cadence > 0 else 0

    if deadband is not None:
        pad_ticks = _to_nonneg_duration_ticks(deadband, unit_code, "deadband")
    else:
        pad_ticks = cadence // 2

    if n > 1 and gap_ticks > 0:
        splits = np.flatnonzero(diffs > gap_ticks) + 1
    else:
        splits = np.empty(0, np.int64)

    starts_idx = np.concatenate(([0], splits))
    ends_idx = np.concatenate((splits, [n]))

    merged: list[tuple[int, int]] = []
    for s_idx, e_idx in zip(starts_idx.tolist(), ends_idx.tolist(), strict=True):
        r0 = int(ticks[s_idx]) - pad_ticks
        r1 = int(ticks[e_idx - 1]) + pad_ticks + 1
        if merged and r0 <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], r1))
        else:
            merged.append((r0, r1))

    return np.array(merged, dtype=np.int64).view(dt_dtype)
