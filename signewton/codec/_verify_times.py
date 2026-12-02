# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Garry Boyer
"""Time-axis and time-block verification checks for ``signewton.codec.verify``."""

import math

import numpy as np

from . import _args, _format
from ._sizing import TimeBlockSizing
from ._verify_common import (
    MAX_REPORTED,
    TIME_SLACK,
    Violation,
    block_of,
    report_blocks,
)
from ._verify_decode import Decoded


def ref_ticks_to_block_sizes(
    ticks: np.ndarray, unit_code: int, sizing: TimeBlockSizing
) -> np.ndarray:
    """Pure-NumPy independent reference implementation of epoch-aligned block sizing.

    Used by ``signewton.codec.verify`` so it does not check Rust's block sizing against
    itself.
    """
    n = ticks.shape[0]
    if n == 0:
        return np.empty(0, dtype=np.int64)
    if (ticks == _format.INT64_MIN).any():
        raise ValueError("times contain NaT")
    if n > 1:
        dec = np.flatnonzero(ticks[1:] < ticks[:-1])
        if dec.size:
            raise _args.decrease_error(ticks, int(dec[0]) + 1)
    durations = sorted(
        {
            _args.to_ticks(d, unit_code, "preferred_durations", duration=True)
            for d in sizing.preferred_durations
        }
    )
    if not durations or durations[0] <= 0:
        raise ValueError("preferred_durations must be non-empty positive durations")

    def bucket_counts(dur: int) -> np.ndarray:
        buckets = ticks // dur
        boundaries = np.flatnonzero(buckets[1:] != buckets[:-1]) + 1
        starts = np.empty(boundaries.shape[0] + 2, dtype=np.int64)
        starts[0] = 0
        starts[1:-1] = boundaries
        starts[-1] = n
        return np.diff(starts)

    max_len = int(sizing.max_block_len)
    target = float(sizing.preferred_size)
    best_counts: np.ndarray | None = None
    best_score = math.inf
    for dur in durations:
        counts = bucket_counts(dur)
        if int(counts.max()) > max_len:
            continue
        med = float(np.median(counts))
        score = abs(math.log(med / target))
        if score < best_score:
            best_score = score
            best_counts = counts
    if best_counts is not None:
        return best_counts
    dur = durations[0]
    counts = bucket_counts(dur)
    while int(counts.max()) > max_len and dur >= 2:
        dur //= 2
        counts = bucket_counts(dur)
    if int(counts.max()) <= max_len:
        return counts
    out: list[int] = []
    for c in counts.tolist():
        while c > max_len:
            out.append(max_len)
            c -= max_len
        if c:
            out.append(c)
    return np.array(out, dtype=np.int64)


def in_ranges(ticks: np.ndarray, ranges: np.ndarray) -> np.ndarray:
    """Returns a boolean mask of ticks contained in any sorted, disjoint ``[start,
    end)`` range.
    """
    if not ranges.shape[0]:
        return np.zeros(ticks.shape[0], np.bool_)
    idx = np.searchsorted(ranges[:, 0], ticks, side="right") - 1
    return np.asarray(
        (idx >= 0) & (ticks < ranges[np.maximum(idx, 0), 1]), dtype=np.bool_
    )


def neighbour_intervals(
    old: Decoded, encoded: np.ndarray, sizes: np.ndarray
) -> np.ndarray:
    """Computes per-block max mean interval of adjacent carried-over stored blocks."""
    assert old.ticks is not None
    num_blocks = sizes.shape[0]
    means = np.zeros(num_blocks)
    for block_idx in range(old.num_blocks):
        if not encoded[block_idx] and old.sizes[block_idx] > 1:
            first, last = (
                int(old.ticks[old.offsets[block_idx]]),
                int(old.ticks[old.offsets[block_idx + 1] - 1]),
            )
            means[block_idx] = (last - first) / (int(old.sizes[block_idx]) - 1)
    allowance = np.zeros(num_blocks)
    stored = np.flatnonzero(~encoded & (sizes > 0))
    for block_idx in np.flatnonzero(encoded).tolist():
        before = stored[stored < block_idx]
        after = stored[stored > block_idx]
        for neighbour in ([before[-1]] if before.shape[0] else []) + (
            [after[0]] if after.shape[0] else []
        ):
            allowance[block_idx] = max(allowance[block_idx], means[neighbour])
    return allowance


def check_times(
    found: list[Violation],
    given: np.ndarray,
    got: np.ndarray,
    sizes: np.ndarray,
    offsets: np.ndarray,
    encoded: np.ndarray,
    time_error: float,
    allowance: np.ndarray | None,
) -> None:
    """Checks monotonicity, exact-time fidelity, and ``time_error`` bounds."""
    steps = np.diff(got)
    if (steps < 0).any():
        first = int(np.flatnonzero(steps < 0)[0]) + 1
        found.append(
            Violation(
                "times", block_of(offsets, first), f"time of sample {first} decreases"
            )
        )
    rounded, wrong, first_wrong, largest, far, mean_interval = _time_stats(
        given, got, offsets, encoded, time_error
    )
    report_blocks(
        found,
        "times",
        ~rounded,
        wrong,
        first_wrong,
        "times stored exactly decoded differently",
    )
    if allowance is not None:
        mean_interval = np.maximum(mean_interval, allowance)
    cap = time_error * TIME_SLACK * mean_interval * (1 + 1e-12) + 1e-6
    for block_idx in np.flatnonzero(rounded & (largest > cap))[:MAX_REPORTED].tolist():
        found.append(
            Violation(
                "time_error",
                block_idx,
                f"a time moved {largest[block_idx]:g} ticks, over {TIME_SLACK} x "
                f"{time_error} x the mean interval {mean_interval[block_idx]:g}",
            )
        )
    for block_idx in np.flatnonzero(rounded & (far > sizes // 20))[
        :MAX_REPORTED
    ].tolist():
        found.append(
            Violation(
                "time_error",
                block_idx,
                f"{far[block_idx]} of {sizes[block_idx]} times moved more "
                f"than {time_error} x their own interval (at most 1 in 20)",
            )
        )


def check_block_start_times(
    found: list[Violation],
    start_times: np.ndarray | None,
    decoded_ticks: np.ndarray | None,
    sizes: np.ndarray,
    offsets: np.ndarray,
    encoded: np.ndarray,
    unit: int,
) -> None:
    """Checks returned ``block_start_times`` against decoded block first timestamps."""
    if unit == 0:
        if start_times is not None:
            found.append(
                Violation("stats", -1, "untimed block group returned block_start_times")
            )
        return
    if start_times is None:
        found.append(
            Violation("stats", -1, "timed block group missing block_start_times")
        )
        return
    blocks = np.flatnonzero(encoded)
    want_dtype = np.dtype(f"datetime64[{_format.TIME_UNIT_NAMES[unit]}]")
    if start_times.dtype != want_dtype or start_times.shape != blocks.shape:
        found.append(
            Violation(
                "stats",
                -1,
                f"block_start_times has dtype {start_times.dtype} and shape "
                f"{start_times.shape}, expected {want_dtype} and {blocks.shape}",
            )
        )
        return
    assert decoded_ticks is not None
    got_ticks = start_times.view(np.int64)
    block_sizes = sizes[blocks]
    if decoded_ticks.shape[0]:
        safe_off = np.minimum(offsets[blocks], decoded_ticks.shape[0] - 1)
        want_ticks = np.where(
            block_sizes > 0, decoded_ticks[safe_off], _format.INT64_MIN
        )
    else:
        want_ticks = np.full(blocks.shape[0], _format.INT64_MIN, dtype=np.int64)
    for pos in np.flatnonzero(got_ticks != want_ticks).tolist():
        block_idx = int(blocks[pos])
        found.append(
            Violation(
                "stats",
                block_idx,
                f"block_start_times {int(got_ticks[pos])}, not {int(want_ticks[pos])}",
            )
        )


def _time_stats(
    given: np.ndarray,
    got: np.ndarray,
    offsets: np.ndarray,
    encoded: np.ndarray,
    time_error: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Computes per-block timestamp rounding status, exact mismatches, max displacement,
    and outlier counts.
    """
    # A block is eligible for rounding iff it was encoded with time_error > 0, has >= 3
    # ticks, and was not already uniform. Unsigned subtraction keeps all non-decreasing
    # gaps exact.
    num_blocks = offsets.shape[0] - 1
    rounded = np.zeros(num_blocks, np.bool_)
    wrong = np.zeros(num_blocks, np.int64)
    first_wrong = np.full(num_blocks, -1, np.int64)
    largest = np.zeros(num_blocks)
    far = np.zeros(num_blocks, np.int64)
    mean_interval = np.zeros(num_blocks)
    if num_blocks == 0:
        return rounded, wrong, first_wrong, largest, far, mean_interval

    # Fast vectorized path when timestamps must decode bit-for-bit identically.
    if time_error <= 0:
        mismatch = got != given
        if bool(mismatch.any()):
            bad_pos = np.flatnonzero(mismatch)
            bad_blocks = np.searchsorted(offsets[1:], bad_pos, side="right")
            counts = np.bincount(bad_blocks, minlength=num_blocks)
            wrong[:] = counts
            first_seen = np.r_[True, bad_blocks[1:] != bad_blocks[:-1]]
            first_wrong[bad_blocks[first_seen]] = bad_pos[first_seen]
        return rounded, wrong, first_wrong, largest, far, mean_interval

    u_given = given.view(np.uint64)
    for block_idx in range(num_blocks):
        first, end = int(offsets[block_idx]), int(offsets[block_idx + 1])
        if first == end:
            continue
        g = given[first:end]
        d = got[first:end]
        ug = u_given[first:end]
        if encoded[block_idx] and time_error > 0 and end - first >= 3:
            gaps = ug[1:] - ug[:-1]
            if bool(np.any(gaps != gaps[0])):
                rounded[block_idx] = True
        if not rounded[block_idx]:
            mismatch = d != g
            cnt = int(np.count_nonzero(mismatch))
            if cnt:
                wrong[block_idx] = cnt
                first_wrong[block_idx] = first + int(np.flatnonzero(mismatch)[0])
            continue
        mean_interval[block_idx] = float(ug[-1] - ug[0]) / (end - first - 1)
        hi = np.maximum(d, g).view(np.uint64)
        lo = np.minimum(d, g).view(np.uint64)
        moves = (hi - lo).astype(np.float64)
        largest[block_idx] = float(moves.max())
        gaps_f = (ug[1:] - ug[:-1]).astype(np.float64)
        own = np.full(end - first, np.inf)
        own[1:] = gaps_f
        own[:-1] = np.minimum(own[:-1], gaps_f)
        far[block_idx] = int(np.count_nonzero(moves > time_error * own))
    return rounded, wrong, first_wrong, largest, far, mean_interval
