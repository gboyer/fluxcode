# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Garry Boyer
"""Independent post-hoc verifier for fluxcode's encoding and update guarantees
(ENCODER.md §6).

Each public function takes a fluxcode call's return value followed by that call's own
arguments and returns a list of ``Violation`` objects (empty when every guarantee
holds):

    result = fluxcode.encode_group(x, params, block_len=1000, times=t)
    for violation in fluxcode.verify.encode_group(
        result, x, params, block_len=1000, times=t
    ):
        log.error("fluxcode: %s", violation)

Checks use only the decoder and wire-format metadata columns (never the encoder, except
in ``fixed_point``), so an encoder bug cannot mask itself.

Violation ``check`` names:
    - ``"decode"``: compressed output failed to decode.
    - ``"layout"``: time unit, block count, block sizes, or re-encoded block indices
      mismatch.
    - ``"stats"``: returned ``block_min``, ``block_max``, or ``block_mean`` mismatch.
    - ``"nonfinite"``: NaN/±inf did not round-trip, or a finite sample decoded
      non-finite.
    - ``"range_bound"``: sample error exceeded ``range / (2^min_quantize_bits - 1/2)``
      (or tolerance).
    - ``"fine_bound"``: uncoarsenable block error exceeded ``range /
      (2^max_quantize_bits - 1/2)``.
    - ``"step_bound"``: sample error exceeded its stored grid's half-step (or escaped
      sample bound).
    - ``"untouched"``: carried-over block in an update decoded differently.
    - ``"times"``: exact timestamp changed, or decoded timestamps are not
      non-decreasing.
    - ``"time_error"``: rounded timestamp exceeded max displacement or 5% local-interval
      outlier cap.
    - ``"time_block"``: timestamp decoded outside its time block ``[start, end]``.
    - ``"fixed_point"``: re-encoding decoded data changed values or diverged on the
      third encode.
    - ``"decimal"``: guaranteed-exact decimal block changed a finite sample.
"""

from collections.abc import Iterable, Mapping
from dataclasses import replace
from typing import Literal

import numpy as np
import numpy.typing as npt

from . import (
    _api,
    _args,
    _group,
    _sizing,
    _verify_common,
    _verify_decode,
    _verify_times,
    _verify_values,
)
from ._args import DurationLike, RangesLike, TimeLike
from ._sizing import DEFAULT_TIME_BLOCK_SIZING, TimeBlockSizing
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
from ._verify_common import NOISE_FLOOR_MIN_SAMPLES, TIME_SLACK, Violation

__all__ = [
    "NOISE_FLOOR_MIN_SAMPLES",
    "TIME_SLACK",
    "Violation",
    "encode",
    "encode_blocks",
    "encode_group",
    "encode_tagged",
    "encode_time_blocks",
    "fixed_point",
    "replace_time_blocks",
    "update",
    "update_time_blocks",
]


# ======================================================================================
# Encoding verifiers
# ======================================================================================


def encode_group(
    result: EncodedGroup,
    samples: npt.ArrayLike,
    params: Params = DEFAULT_PARAMS,
    *,
    block_len: int,
    times: npt.ArrayLike | None = None,
    time_unit: TimeUnit | None = None,
    tag: str | None = None,
    absolute_tolerance: float = 0.0,
    effort: int = DEFAULT_EFFORT,
    decimals: int | None = None,
) -> list[Violation]:
    """Verifies the result of ``fluxcode.encode_group(samples, params, ...)``.

    Args:
        result: ``EncodedGroup`` returned by ``fluxcode.encode_group``.
        samples: Original input samples passed to ``encode_group``.
        params: Encoder parameters passed to ``encode_group``.
        block_len: Block length passed to ``encode_group``.
        times: Optional timestamps passed to ``encode_group``.
        time_unit: Optional time unit passed to ``encode_group``.
        tag: Optional series tag passed to ``encode_group``.
        absolute_tolerance: Acceptable absolute error passed to ``encode_group``.
        effort: Ignored (effort never affects decoded values).
        decimals: Optional decimal places to verify bit-exact decimal preservation.

    Returns:
        List of detected ``Violation`` records (empty if all guarantees hold).
    """
    del effort
    series = _args.as_series(samples)
    ticks, unit = _args.series_ticks(times, time_unit, series.shape[0])
    return _check_encode(
        result,
        series,
        _args.fixed_sizes(series.shape[0], block_len),
        ticks,
        unit,
        params,
        tag=tag,
        absolute_tolerance=absolute_tolerance,
        decimals=decimals,
    )


def encode_blocks(
    result: EncodedGroup,
    samples: npt.ArrayLike,
    block_sizes: npt.ArrayLike,
    params: Params = DEFAULT_PARAMS,
    *,
    times: npt.ArrayLike | None = None,
    time_unit: TimeUnit | None = None,
    tag: str | None = None,
    absolute_tolerance: float = 0.0,
    effort: int = DEFAULT_EFFORT,
    decimals: int | None = None,
) -> list[Violation]:
    """Verifies the result of ``fluxcode.encode_blocks(samples, block_sizes, params,
    ...)``.

    Args:
        result: ``EncodedGroup`` returned by ``fluxcode.encode_blocks``.
        samples: Original input samples passed to ``encode_blocks``.
        block_sizes: Per-block sample counts passed to ``encode_blocks``.
        params: Encoder parameters passed to ``encode_blocks``.
        times: Optional timestamps passed to ``encode_blocks``.
        time_unit: Optional time unit passed to ``encode_blocks``.
        tag: Optional series tag passed to ``encode_blocks``.
        absolute_tolerance: Acceptable absolute error passed to ``encode_blocks``.
        effort: Ignored (effort never affects decoded values).
        decimals: Optional decimal places to verify bit-exact decimal preservation.

    Returns:
        List of detected ``Violation`` records (empty if all guarantees hold).
    """
    del effort
    series = _args.as_series(samples, allow_empty=True)
    ticks, unit = _args.series_ticks(times, time_unit, series.shape[0])
    return _check_encode(
        result,
        series,
        _args.as_block_sizes(block_sizes),
        ticks,
        unit,
        params,
        tag=tag,
        absolute_tolerance=absolute_tolerance,
        decimals=decimals,
    )


def encode_tagged(
    result: EncodedGroup,
    series: Mapping[str, SeriesInput],
    params: Params = DEFAULT_PARAMS,
    *,
    block_sizing: int | TimeBlockSizing = DEFAULT_TIME_BLOCK_SIZING,
    time_unit: TimeUnit | None = None,
    effort: int = DEFAULT_EFFORT,
    order: Literal["shape", "tag", "input"] = "shape",
    decimals: int | None = None,
) -> list[Violation]:
    """Verifies the result of ``fluxcode.encode_tagged(series, params, ...)``.

    Args:
        result: ``EncodedGroup`` returned by ``fluxcode.encode_tagged``.
        series: Original tag -> ``SeriesInput`` mapping passed to ``encode_tagged``.
        params: Encoder parameters passed to ``encode_tagged``.
        block_sizing: Fallback block sizing passed to ``encode_tagged``.
        time_unit: Optional time unit passed to ``encode_tagged``.
        effort: Ignored (effort never affects decoded values).
        order: Storage order passed to ``encode_tagged`` (``"shape"``, ``"tag"``, or
            ``"input"``).
        decimals: Optional decimal places to verify bit-exact decimal preservation.

    Returns:
        List of detected ``Violation`` records (empty if all guarantees hold).
    """
    del effort
    tags = list(series)
    arrays: dict[str, np.ndarray] = {}
    sizes_map: dict[str, np.ndarray] = {}
    ticks_map: dict[str, np.ndarray] = {}
    tol_map: dict[str, float] = {}
    unit_code: int | None = None
    for tag in tags:
        item = series[tag]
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
        arrays[tag] = arr
        sizes_map[tag] = sizes
        ticks_map[tag] = ticks
        tol_map[tag] = float(item.absolute_tolerance)
    expected_unit = unit_code or 0

    found: list[Violation] = []
    new = _verify_decode.decode_or_report(result.payload, found)
    if new is None:
        return found
    if new.tags is None or new.series_block_counts is None:
        return [Violation("layout", -1, "decoded group is missing series tags")]
    if result.tags != new.tags:
        return [
            Violation(
                "layout",
                -1,
                f"result.tags {result.tags!r} does not match decoded tags {new.tags!r}",
            )
        ]
    if result.series_block_counts is None or not np.array_equal(
        result.series_block_counts, new.series_block_counts
    ):
        return [
            Violation(
                "layout",
                -1,
                "result.series_block_counts does not match decoded series_block_counts",
            )
        ]
    if len(new.tags) != len(tags) or set(new.tags) != set(tags):
        return [
            Violation(
                "layout",
                -1,
                f"decoded tags {new.tags!r} do not match input tags {tuple(tags)!r}",
            )
        ]
    if order == "input" and new.tags != tuple(tags):
        return [
            Violation(
                "layout",
                -1,
                f"order='input' expected tags {tuple(tags)!r}, got {new.tags!r}",
            )
        ]
    if order == "tag" and list(new.tags) != sorted(tags, key=str.encode):
        return [
            Violation(
                "layout",
                -1,
                f"order='tag' expected byte-sorted tags, got {new.tags!r}",
            )
        ]
    if new.unit != expected_unit:
        return [
            Violation("layout", -1, f"time unit code {new.unit}, not {expected_unit}")
        ]
    expected_counts = np.array([sizes_map[t].shape[0] for t in new.tags], np.int64)
    if not np.array_equal(new.series_block_counts, expected_counts):
        return [
            Violation(
                "layout",
                -1,
                f"series_block_counts {_verify_common.summary(new.series_block_counts)}"
                f", not {_verify_common.summary(expected_counts)}",
            )
        ]

    all_sizes = (
        np.concatenate([sizes_map[t] for t in new.tags])
        if new.tags
        else np.empty(0, np.int64)
    )
    if new.num_blocks != all_sizes.shape[0] or not np.array_equal(new.sizes, all_sizes):
        return [
            Violation(
                "layout",
                -1,
                f"block sizes {_verify_common.summary(new.sizes)}, not "
                f"{_verify_common.summary(all_sizes)}",
            )
        ]
    all_values = (
        np.concatenate([arrays[t] for t in new.tags])
        if new.tags
        else np.empty(0, np.float64)
    )
    encoded = np.ones(all_sizes.shape[0], np.bool_)
    block_tols = (
        np.concatenate(
            [np.full(sizes_map[t].shape[0], tol_map[t], np.float64) for t in new.tags]
        )
        if all_sizes.shape[0]
        else np.empty(0, np.float64)
    )
    _verify_values.check_values(
        found,
        all_values,
        new,
        all_sizes,
        encoded,
        params,
        result,
        absolute_tolerance=block_tols,
    )
    if decimals is not None:
        _verify_values.check_decimals(
            found,
            all_values,
            new,
            all_sizes,
            encoded,
            params,
            decimals,
            absolute_tolerance=block_tols,
        )
    if new.ticks is not None:
        block_off = 0
        sample_off = 0
        for tag in new.tags:
            s_sizes = sizes_map[tag]
            n_blocks = int(s_sizes.shape[0])
            n_samples = int(s_sizes.sum())
            s_offsets = np.empty(n_blocks + 1, np.int64)
            s_offsets[0] = 0
            np.cumsum(s_sizes, out=s_offsets[1:])
            series_found: list[Violation] = []
            _verify_times.check_times(
                series_found,
                ticks_map[tag],
                new.ticks[sample_off : sample_off + n_samples],
                s_sizes,
                s_offsets,
                np.ones(n_blocks, np.bool_),
                params.time_error,
                None,
                None,
            )
            for v in series_found:
                found.append(
                    v._replace(
                        block=v.block + block_off if v.block >= 0 else -1,
                        message=f"series {tag!r}: {v.message}",
                    )
                )
            block_off += n_blocks
            sample_off += n_samples
    _verify_times.check_block_start_times(
        found,
        result.block_start_times,
        new.ticks,
        all_sizes,
        new.offsets,
        encoded,
        expected_unit,
    )
    return found


def encode_time_blocks(
    result: EncodedGroup,
    samples: npt.ArrayLike,
    times: npt.ArrayLike,
    params: Params = DEFAULT_PARAMS,
    *,
    start_time: TimeLike,
    block_duration: DurationLike,
    end_time: TimeLike | None = None,
    time_unit: TimeUnit | None = None,
    tag: str | None = None,
    absolute_tolerance: float = 0.0,
    effort: int = DEFAULT_EFFORT,
    decimals: int | None = None,
) -> list[Violation]:
    """Verifies the result of ``fluxcode.encode_time_blocks(samples, times, params,
    ...)``.

    Args:
        result: ``EncodedGroup`` returned by ``fluxcode.encode_time_blocks``.
        samples: Original input samples passed to ``encode_time_blocks``.
        times: Original timestamps passed to ``encode_time_blocks``.
        params: Encoder parameters passed to ``encode_time_blocks``.
        start_time: Block 0 anchor time passed to ``encode_time_blocks``.
        block_duration: Fixed block duration passed to ``encode_time_blocks``.
        end_time: Optional exclusive upper bound passed to ``encode_time_blocks``.
        time_unit: Optional time unit passed to ``encode_time_blocks``.
        tag: Optional series tag passed to ``encode_time_blocks``.
        absolute_tolerance: Acceptable absolute error passed to ``encode_time_blocks``.
        effort: Ignored (effort never affects decoded values).
        decimals: Optional decimal places to verify bit-exact decimal preservation.

    Returns:
        List of detected ``Violation`` records (empty if all guarantees hold).
    """
    del end_time, effort
    series = _args.as_series(samples, allow_empty=True)
    ticks, unit = _args.series_ticks(times, time_unit, series.shape[0])
    assert ticks is not None
    start = _args.to_ticks(start_time, unit, "start_time")
    duration = _args.to_ticks(block_duration, unit, "block_duration", duration=True)
    ids = _verify_times.time_block_ids(ticks, start, duration)
    sizes = (
        np.bincount(ids, minlength=0).astype(np.int64)
        if ids.shape[0]
        else np.zeros(0, np.int64)
    )
    return _check_encode(
        result,
        series,
        sizes,
        ticks,
        unit,
        params,
        time_blocks=(start, duration),
        tag=tag,
        absolute_tolerance=absolute_tolerance,
        decimals=decimals,
    )


def encode(
    result: EncodedSeries,
    samples: npt.ArrayLike,
    params: Params = DEFAULT_PARAMS,
    *,
    block_len: int,
    blocks_per_group: int,
    times: npt.ArrayLike | None = None,
    time_unit: TimeUnit | None = None,
    absolute_tolerance: float = 0.0,
    effort: int = DEFAULT_EFFORT,
    decimals: int | None = None,
) -> list[Violation]:
    """Verifies the result of ``fluxcode.encode(samples, params, ...)`` across all block
    groups.

    Args:
        result: ``EncodedSeries`` returned by ``fluxcode.encode``.
        samples: Original input samples passed to ``encode``.
        params: Encoder parameters passed to ``encode``.
        block_len: Block length passed to ``encode``.
        blocks_per_group: Blocks per group passed to ``encode``.
        times: Optional timestamps passed to ``encode``.
        time_unit: Optional time unit passed to ``encode``.
        absolute_tolerance: Acceptable absolute error passed to ``encode``.
        effort: Ignored (effort never affects decoded values).
        decimals: Optional decimal places to verify bit-exact decimal preservation.

    Returns:
        List of detected ``Violation`` records, with each message prefixed by its group
        index.
    """
    del effort
    series = _args.as_series(samples)
    ticks, unit = _args.series_ticks(times, time_unit, series.shape[0])
    per_group = block_len * blocks_per_group
    num_groups = -(-series.shape[0] // per_group)
    found = []
    if len(result.groups) != num_groups:
        return [
            Violation(
                "layout", -1, f"{len(result.groups)} block groups, not {num_groups}"
            )
        ]
    for group_idx, encoded in enumerate(result.groups):
        part = slice(group_idx * per_group, (group_idx + 1) * per_group)
        chunk = series[part]
        for violation in _check_encode(
            encoded,
            chunk,
            _args.fixed_sizes(chunk.shape[0], block_len),
            None if ticks is None else ticks[part],
            unit,
            params,
            absolute_tolerance=absolute_tolerance,
            decimals=decimals,
        ):
            found.append(
                violation._replace(
                    message=f"block group {group_idx}: {violation.message}"
                )
            )
    return found


# ======================================================================================
# Update verifiers
# ======================================================================================


def update(
    result: UpdatedGroup,
    group: bytes,
    blocks: Mapping[int, npt.ArrayLike],
    params: Params = DEFAULT_PARAMS,
    *,
    times: Mapping[int, npt.ArrayLike] | None = None,
    time_unit: TimeUnit | None = None,
    absolute_tolerance: float = 0.0,
    effort: int = DEFAULT_EFFORT,
    decimals: int | None = None,
) -> list[Violation]:
    """Verifies the result of ``fluxcode.update(group, blocks, params, ...)``.

    Args:
        result: ``UpdatedGroup`` returned by ``fluxcode.update``.
        group: Original compressed block group bytes before the update.
        blocks: Replacement/appended block mapping passed to ``update``.
        params: Encoder parameters passed to ``update``.
        times: Optional timestamp mapping passed to ``update``.
        time_unit: Optional time unit passed to ``update``.
        absolute_tolerance: Acceptable absolute error passed to ``update``.
        effort: Ignored (effort never affects decoded values).
        decimals: Optional decimal places to verify bit-exact decimal preservation.

    Returns:
        List of detected ``Violation`` records (empty if all guarantees hold).
    """
    del effort
    # Reconstruct the expected series by combining decoded untouched blocks from `group`
    # with the new blocks, then verify untouched blocks bit-for-bit and new blocks
    # against bounds.
    old = _verify_decode.decode(group)
    if time_unit is not None:
        _args.check_stored_time_unit(time_unit, old.unit)
    indices, new_values, new_sizes, new_ticks = _args.update_blocks(
        blocks, times, old.unit
    )
    num_blocks = max(old.num_blocks, int(indices[-1]) + 1 if indices.shape[0] else 0)
    sizes = np.zeros(num_blocks, np.int64)
    sizes[: old.num_blocks] = old.sizes
    sizes[indices] = new_sizes
    encoded = np.zeros(num_blocks, np.bool_)
    encoded[indices] = True
    encoded[old.num_blocks :] = True
    sources = np.where(encoded, 1, 0)
    values, ticks = _verify_decode.assemble(
        sizes,
        sources,
        [old.values, new_values],
        None if old.ticks is None or new_ticks is None else [old.ticks, new_ticks],
        [
            _verify_decode.block_positions(
                old.offsets, ~encoded[: old.num_blocks], old.sizes
            ),
            np.arange(new_values.shape[0]),
        ],
    )
    allowance = None
    if old.ticks is not None and params.time_error > 0:
        allowance = _verify_times.neighbour_intervals(old, encoded, sizes)
    return _check_result(
        result,
        values,
        ticks,
        sizes,
        encoded,
        old.unit,
        params,
        params.time_error,
        allowance=allowance,
        expected_tags=old.tags,
        absolute_tolerance=absolute_tolerance,
        decimals=decimals,
    )


def update_time_blocks(
    result: UpdatedGroup,
    group: bytes,
    samples: npt.ArrayLike,
    times: npt.ArrayLike,
    params: Params = DEFAULT_PARAMS,
    *,
    start_time: TimeLike,
    block_duration: DurationLike,
    end_time: TimeLike | None = None,
    delete_ranges: RangesLike | None = None,
    time_unit: TimeUnit | None = None,
    absolute_tolerance: float = 0.0,
    effort: int = DEFAULT_EFFORT,
    decimals: int | None = None,
) -> list[Violation]:
    """Verifies the result of ``fluxcode.update_time_blocks(group, samples, times,
    params, ...)``.

    Args:
        result: ``UpdatedGroup`` returned by ``fluxcode.update_time_blocks``.
        group: Original compressed block group bytes before the update.
        samples: Incoming samples passed to ``update_time_blocks``.
        times: Incoming timestamps passed to ``update_time_blocks``.
        params: Encoder parameters passed to ``update_time_blocks``.
        start_time: Block 0 anchor time.
        block_duration: Fixed block duration.
        end_time: Optional exclusive upper bound passed to ``update_time_blocks``.
        delete_ranges: Optional deletion ranges passed to ``update_time_blocks``.
        time_unit: Optional time unit passed to ``update_time_blocks``.
        absolute_tolerance: Acceptable absolute error passed to ``update_time_blocks``.
        effort: Ignored (effort never affects decoded values).
        decimals: Optional decimal places to verify bit-exact decimal preservation.

    Returns:
        List of detected ``Violation`` records (empty if all guarantees hold).
    """
    del end_time, effort
    # Compute the reference post-update series directly by filtering old samples against
    # delete_ranges and incoming timestamps, then stable-sorting survivors with new
    # samples.
    old = _verify_decode.decode(group)
    if old.ticks is None:
        raise ValueError("the block group has no time axis")
    new_values, new_ticks, start, duration, ranges = _args.time_blocks_update(
        samples, times, start_time, block_duration, delete_ranges, time_unit, old.unit
    )
    new_ids = _verify_times.time_block_ids(new_ticks, start, duration)
    old_ids = np.repeat(np.arange(old.num_blocks), old.sizes)
    deleted = _verify_times.in_ranges(old.ticks, ranges) | np.isin(old.ticks, new_ticks)
    kept = ~deleted
    num_blocks = max(old.num_blocks, int(new_ids.max()) + 1 if new_ids.shape[0] else 0)
    changed = np.zeros(num_blocks, np.bool_)
    changed[old_ids[deleted]] = True
    changed[new_ids] = True
    changed[old.num_blocks :] = True
    merged_ids = np.concatenate([old_ids[kept], new_ids])
    merged_ticks = np.concatenate([old.ticks[kept], new_ticks])
    order = np.lexsort((merged_ticks, merged_ids))
    merged_values = np.concatenate([old.values[kept], new_values])[order]
    sizes = np.bincount(merged_ids, minlength=num_blocks).astype(np.int64)
    met = _verify_times.met_blocks(ranges, start, duration, old.num_blocks, num_blocks)
    # Re-encoded blocks must cover all changed blocks and stay within changed | met.
    reported = np.asarray(result.indices, np.int64)
    if reported.shape[0] and (reported.min() < 0 or reported.max() >= num_blocks):
        return [
            Violation(
                "layout",
                -1,
                f"re-encoded indices {_verify_common.summary(reported)} outside the "
                f"{num_blocks} blocks",
            )
        ]
    encoded = np.zeros(num_blocks, np.bool_)
    encoded[reported] = True
    if not (changed <= encoded).all() or not (encoded <= changed | met).all():
        return [
            Violation(
                "layout",
                -1,
                f"re-encoded blocks {_verify_common.summary(reported)}: must include "
                f"{_verify_common.summary(np.flatnonzero(changed))} and lie within "
                f"{_verify_common.summary(np.flatnonzero(changed | met))}",
            )
        ]
    return _check_result(
        result,
        merged_values,
        merged_ticks[order],
        sizes,
        encoded,
        old.unit,
        params,
        0.0,
        time_blocks=(start, duration),
        expected_tags=old.tags,
        absolute_tolerance=absolute_tolerance,
        decimals=decimals,
    )


def replace_time_blocks(
    result: UpdatedGroup,
    group: bytes,
    blocks: Iterable[int],
    samples: npt.ArrayLike,
    times: npt.ArrayLike,
    params: Params = DEFAULT_PARAMS,
    *,
    start_time: TimeLike,
    block_duration: DurationLike,
    end_time: TimeLike | None = None,
    time_unit: TimeUnit | None = None,
    absolute_tolerance: float = 0.0,
    effort: int = DEFAULT_EFFORT,
    decimals: int | None = None,
) -> list[Violation]:
    """Verifies the result of ``fluxcode.replace_time_blocks(group, blocks, samples,
    times, params, ...)``.

    Args:
        result: ``UpdatedGroup`` returned by ``fluxcode.replace_time_blocks``.
        group: Original compressed block group bytes before replacement.
        blocks: Declared block indices passed to ``replace_time_blocks``.
        samples: Replacement samples passed to ``replace_time_blocks``.
        times: Replacement timestamps passed to ``replace_time_blocks``.
        params: Encoder parameters passed to ``replace_time_blocks``.
        start_time: Block 0 anchor time.
        block_duration: Fixed block duration.
        end_time: Optional exclusive upper bound passed to ``replace_time_blocks``.
        time_unit: Optional time unit passed to ``replace_time_blocks``.
        absolute_tolerance: Acceptable absolute error passed to ``replace_time_blocks``.
        effort: Ignored (effort never affects decoded values).
        decimals: Optional decimal places to verify bit-exact decimal preservation.

    Returns:
        List of detected ``Violation`` records (empty if all guarantees hold).
    """
    del end_time, effort
    old = _verify_decode.decode(group)
    if old.ticks is None:
        raise ValueError("the block group has no time axis")
    declared = _args.block_list(blocks)
    new_values, new_ticks, start, duration, _ = _args.time_blocks_update(
        samples, times, start_time, block_duration, None, time_unit, old.unit
    )
    new_ids = _verify_times.time_block_ids(new_ticks, start, duration)
    if not declared.shape[0]:
        if result.payload != group or np.asarray(result.indices).shape[0]:
            return [
                Violation(
                    "layout", -1, "no blocks declared, but the block group changed"
                )
            ]
        return []
    num_blocks = max(old.num_blocks, int(declared[-1]) + 1)
    encoded = np.zeros(num_blocks, np.bool_)
    encoded[declared] = True
    encoded[old.num_blocks :] = True
    sizes = np.zeros(num_blocks, np.int64)
    sizes[: old.num_blocks] = old.sizes
    sizes[encoded] = 0
    sizes += np.bincount(new_ids, minlength=num_blocks)[:num_blocks]
    sources = np.where(encoded, 1, 0)
    values, ticks = _verify_decode.assemble(
        sizes,
        sources,
        [old.values, new_values],
        [old.ticks, new_ticks],
        [
            _verify_decode.block_positions(
                old.offsets, ~encoded[: old.num_blocks], old.sizes
            ),
            np.arange(new_values.shape[0]),
        ],
    )
    return _check_result(
        result,
        values,
        ticks,
        sizes,
        encoded,
        old.unit,
        params,
        params.time_error,
        time_blocks=(start, duration),
        expected_tags=old.tags,
        absolute_tolerance=absolute_tolerance,
        decimals=decimals,
    )


def fixed_point(
    group: bytes,
    params: Params = DEFAULT_PARAMS,
    *,
    absolute_tolerance: float | Mapping[str, float] = 0.0,
    effort: int = DEFAULT_EFFORT,
) -> list[Violation]:
    """Verifies that re-encoding a decoded block group is a fixed point (ENCODER.md §6).

    Skipped (returns empty) when ``params.target_bits_per_sample`` is set.

    Args:
        group: Compressed block group bytes to test.
        params: Encoder parameters used to produce ``group``.
        absolute_tolerance: Scalar tolerance, or tag -> tolerance mapping for tagged
            groups.
        effort: Compression effort for re-encoding.

    Returns:
        List of detected ``Violation`` records (empty if values and third-encode bytes
        match).
    """
    # Decode once, re-encode with exact times, verify decoded values are unchanged, then
    # encode a third time and verify identical compressed bytes.
    if params.target_bits_per_sample is not None:
        return []
    exact = replace(params, time_error=0.0)
    first = _api.decode_group(group)

    def _tol_for(tag: str | None) -> float:
        if isinstance(absolute_tolerance, Mapping):
            return float(absolute_tolerance.get(tag, 0.0)) if tag is not None else 0.0
        return float(absolute_tolerance)

    def _reencode(decoded: DecodedGroup) -> bytes:
        if decoded.tags is None:
            return _api.encode_blocks(
                decoded.values,
                decoded.block_sizes,
                exact,
                times=decoded.times,
                absolute_tolerance=_tol_for(None),
                effort=effort,
            ).payload
        if len(decoded.tags) == 1:
            return _api.encode_blocks(
                decoded.values,
                decoded.block_sizes,
                exact,
                times=decoded.times,
                tag=decoded.tags[0],
                absolute_tolerance=_tol_for(decoded.tags[0]),
                effort=effort,
            ).payload
        split = decoded.series()
        if decoded.times is None:
            tags_list = list(split)
            return _group.encode_tagged(
                tags_list,
                [split[t].values for t in tags_list],
                [split[t].block_sizes for t in tags_list],
                exact,
                None,
                0,
                "input",
                tolerances=[_tol_for(t) for t in tags_list],
                effort=effort,
            ).payload
        return _api.encode_tagged(
            {
                tag: SeriesInput(
                    part.values,
                    part.times,
                    part.block_sizes,
                    absolute_tolerance=_tol_for(tag),
                )
                for tag, part in split.items()
                if part.times is not None
            },
            exact,
            effort=effort,
            order="input",
        ).payload

    second = _reencode(first)
    second_dec = _api.decode_group(second)
    again = second_dec.values
    if not _verify_common.same_doubles(again, first.values):
        moved = np.flatnonzero(again.view(np.int64) != first.values.view(np.int64))
        block = int(
            np.searchsorted(np.cumsum(first.block_sizes), moved[0], side="right")
        )
        return [
            Violation(
                "fixed_point",
                block,
                f"{moved.shape[0]} decoded samples changed on re-encode, first sample "
                f"{int(moved[0])}: {first.values[moved[0]]:.17g} -> "
                f"{again[moved[0]]:.17g}",
            )
        ]
    third = _reencode(second_dec)
    if third != second:
        return [
            Violation(
                "fixed_point", -1, "the third encode's bytes differ from the second's"
            )
        ]
    return []


# ======================================================================================
# Core check orchestration
# ======================================================================================


def _check_encode(
    result: EncodedGroup,
    series: np.ndarray,
    sizes: np.ndarray,
    ticks: np.ndarray | None,
    unit: int,
    params: Params,
    time_blocks: tuple[int, int] | None = None,
    tag: str | None = None,
    absolute_tolerance: float = 0.0,
    decimals: int | None = None,
) -> list[Violation]:
    """Verifies a fresh encode where every block was encoded from ``series``."""
    return _check_result(
        result,
        series,
        ticks,
        sizes,
        np.ones(sizes.shape[0], np.bool_),
        unit,
        params,
        params.time_error,
        time_blocks=time_blocks,
        expected_tags=(tag,) if tag is not None else None,
        absolute_tolerance=absolute_tolerance,
        decimals=decimals,
    )


def _check_result(
    result: EncodedGroup | UpdatedGroup,
    values: np.ndarray,
    ticks: np.ndarray | None,
    sizes: np.ndarray,
    encoded: np.ndarray,
    unit: int,
    params: Params,
    time_error: float,
    *,
    allowance: np.ndarray | None = None,
    time_blocks: tuple[int, int] | None = None,
    expected_tags: tuple[str, ...] | None = None,
    absolute_tolerance: float = 0.0,
    decimals: int | None = None,
) -> list[Violation]:
    """Decodes ``result.payload`` and verifies layout, untouched blocks, value bounds,
    decimals, and times.
    """
    found: list[Violation] = []
    new = _verify_decode.decode_or_report(result.payload, found)
    if new is None:
        return found
    if new.unit != unit:
        return [Violation("layout", -1, f"time unit code {new.unit}, not {unit}")]
    if new.num_blocks != sizes.shape[0] or not np.array_equal(new.sizes, sizes):
        return [
            Violation(
                "layout",
                -1,
                f"block sizes {_verify_common.summary(new.sizes)}, not "
                f"{_verify_common.summary(sizes)}",
            )
        ]
    if new.tags != expected_tags:
        return [
            Violation("layout", -1, f"decoded tags {new.tags!r}, not {expected_tags!r}")
        ]
    expected_counts = (
        np.array([sizes.shape[0]], np.int64) if expected_tags is not None else None
    )
    if (new.series_block_counts is None) != (expected_counts is None) or (
        expected_counts is not None
        and new.series_block_counts is not None
        and not np.array_equal(new.series_block_counts, expected_counts)
    ):
        return [
            Violation(
                "layout",
                -1,
                f"decoded series_block_counts {new.series_block_counts!r}, not "
                f"{expected_counts!r}",
            )
        ]
    if isinstance(result, EncodedGroup):
        if result.tags != expected_tags:
            return [
                Violation(
                    "layout",
                    -1,
                    f"result.tags {result.tags!r}, not {expected_tags!r}",
                )
            ]
        if (result.series_block_counts is None) != (expected_counts is None) or (
            expected_counts is not None
            and result.series_block_counts is not None
            and not np.array_equal(result.series_block_counts, expected_counts)
        ):
            return [
                Violation(
                    "layout",
                    -1,
                    f"result.series_block_counts {result.series_block_counts!r}, not "
                    f"{expected_counts!r}",
                )
            ]
    if isinstance(result, UpdatedGroup) and not np.array_equal(
        result.indices, np.flatnonzero(encoded)
    ):
        return [
            Violation(
                "layout",
                -1,
                f"re-encoded indices {_verify_common.summary(result.indices)}, "
                f"not {_verify_common.summary(np.flatnonzero(encoded))}",
            )
        ]
    if not encoded.all():
        changed = ~np.repeat(encoded, sizes) & ~_verify_common.same_doubles_mask(
            new.values, values
        )
        _verify_common.report_samples(
            found,
            "untouched",
            changed,
            new.offsets,
            "samples of a block not re-encoded changed",
        )
    _verify_values.check_values(
        found,
        values,
        new,
        sizes,
        encoded,
        params,
        result,
        absolute_tolerance=absolute_tolerance,
    )
    if decimals is not None:
        _verify_values.check_decimals(
            found,
            values,
            new,
            sizes,
            encoded,
            params,
            decimals,
            absolute_tolerance=absolute_tolerance,
        )
    if ticks is not None and new.ticks is not None:
        _verify_times.check_times(
            found,
            ticks,
            new.ticks,
            sizes,
            new.offsets,
            encoded,
            time_error,
            allowance,
            time_blocks,
        )
    _verify_times.check_block_start_times(
        found, result.block_start_times, new.ticks, sizes, new.offsets, encoded, unit
    )
    return found
