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
