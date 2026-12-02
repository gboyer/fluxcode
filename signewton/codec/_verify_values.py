# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Garry Boyer
"""Value error-bound, decimal-exactness, and block-statistics checks for
``signewton.codec.verify``.
"""

import numpy as np

from ._format import BLOCK_FLAG_DECIMAL, BLOCK_FLAG_SCALED
from ._types import EncodedGroup, Params, UpdatedGroup
from ._verify_common import (
    MAX_REPORTED,
    NOISE_FLOOR_MIN_SAMPLES,
    Violation,
    report_blocks,
    report_samples,
)
from ._verify_decode import Decoded


def bits_divisor(bits: int) -> float:
    """Divisor of a block's range in the error bound at ``bits`` (ENCODER.md §6).

    2^bits - 1/2, except at 16 bits, where the grid index budget is 65,535 steps
    (not 2^16), so the snapped step's half-step error is only bounded by
    range / 65,535.
    """
    return 65535.0 if bits >= 16 else 2.0**bits - 0.5


def check_values(
    found: list[Violation],
    given: np.ndarray,
    new: Decoded,
    sizes: np.ndarray,
    encoded: np.ndarray,
    params: Params,
    result: EncodedGroup | UpdatedGroup,
    absolute_tolerance: float | np.ndarray = 0.0,
) -> None:
    """Checks non-finite preservation, range/fine/step error bounds, and per-block
    statistics.
    """
    # Evaluate all errors and ranges at half scale (x / 2) so blocks spanning [-DBL_MAX,
    # +DBL_MAX] never overflow during subtraction.
    half_error, lo, hi, magnitude, count, mean, nonfinite_bad, nonfinite_first = (
        _value_stats(given, new.values, new.offsets)
    )
    report_blocks(
        found,
        "nonfinite",
        encoded,
        nonfinite_bad,
        nonfinite_first,
        "non-finite samples didn't decode as themselves",
    )
    with np.errstate(all="ignore"):
        half_range = np.where(count > 0, hi / 2 - lo / 2, 0.0)
        # Allow 4 ULPs (2 at half scale) for quantization + reconstruction rounding.
        half_ulps = 2 * np.spacing(magnitude)
        grid_half = _grid_bounds(new) / 2
        bulk_error, escaped_error = _split_errors(given, new, half_error)
        tol_half = np.asarray(absolute_tolerance, np.float64) / 2
        bounds = [
            (
                "range_bound",
                np.maximum(
                    half_range / bits_divisor(params.min_quantize_bits),
                    tol_half,
                ),
                "range / (2^min_quantize_bits - 1/2) (65,535 at 16 bits), or "
                "absolute_tolerance",
                half_error,
            ),
            ("step_bound", grid_half, "the stored grid's", bulk_error),
            (
                "step_bound",
                np.maximum(
                    grid_half, half_range / (2.0**params.max_quantize_bits - 1) * 2
                ),
                "an escaped sample's: the full range's at max_quantize_bits",
                escaped_error,
            ),
        ]
        if params.target_bits_per_sample is None:
            fine = (params.noise_floor_sigma == 0) | (sizes < NOISE_FLOOR_MIN_SAMPLES)
            fine_bound = np.where(
                fine,
                np.maximum(
                    half_range / bits_divisor(params.max_quantize_bits),
                    tol_half,
                ),
                np.inf,
            )
            bounds.append(
                (
                    "fine_bound",
                    fine_bound,
                    "range / (2^max_quantize_bits - 1/2) (65,535 at 16 bits), or "
                    "absolute_tolerance",
                    half_error,
                )
            )
        for check, half_bound, what, block_error in bounds:
            over = encoded & (count > 0) & ~(block_error <= half_bound + half_ulps)
            for block_idx in np.flatnonzero(over)[:MAX_REPORTED].tolist():
                found.append(
                    Violation(
                        check,
                        block_idx,
                        f"max error {2 * block_error[block_idx]:.17g} over {what} "
                        f"{2 * half_bound[block_idx]:.17g}",
                    )
                )
    _check_stats(found, result, encoded, count, lo, hi, mean, magnitude)


def check_decimals(
    found: list[Violation],
    given: np.ndarray,
    new: Decoded,
    sizes: np.ndarray,
    encoded: np.ndarray,
    params: Params,
    decimals: int,
    absolute_tolerance: float | np.ndarray = 0.0,
) -> None:
    """Checks bit-exact decimal preservation on blocks where ENCODER.md §6 guarantees
    it.
    """
    # A block is guaranteed bit-exact when all finite samples are exact k / 10^decimals
    # with |k| < 2^52 spanning < 2^(max_quantize_bits - 1) steps, decimal grids are
    # enabled, absolute_tolerance does not exceed half a decimal step, and neither
    # target nor noise floor applies.
    if not -22 <= decimals <= 22:
        raise ValueError(f"decimals must be from -22 to 22, got {decimals}")
    if (
        params.target_bits_per_sample is not None
        or params.grids == "binary"
        or not given.shape[0]
    ):
        return
    tol_ok = np.asarray(absolute_tolerance, np.float64) <= 10.0**-decimals / 2
    if not np.any(tol_ok):
        return
    finite = np.isfinite(given)
    with np.errstate(all="ignore"):
        k = (
            np.round(given * 10.0**decimals)
            if decimals >= 0
            else np.round(given / 10.0**-decimals)
        )
        nearest = k / 10.0**decimals if decimals >= 0 else k * 10.0**-decimals
    off = finite & ~((nearest == given) & (np.abs(k) < 2.0**52))
    block_ids = np.repeat(np.arange(sizes.shape[0]), sizes)
    k = np.where(finite, k, np.nan)
    k_lo = np.full(sizes.shape[0], np.inf)
    k_hi = np.full(sizes.shape[0], -np.inf)
    np.fmin.at(k_lo, block_ids, k)
    np.fmax.at(k_hi, block_ids, k)
    checked = (
        encoded
        & tol_ok
        & (np.bincount(block_ids, off, sizes.shape[0]) == 0)
        & (k_hi - k_lo < 2.0 ** (params.max_quantize_bits - 1))
        & ((params.noise_floor_sigma == 0) | (sizes < NOISE_FLOOR_MIN_SAMPLES))
    )
    bad = np.repeat(checked, sizes) & finite & (new.values != given)
    report_samples(
        found,
        "decimal",
        bad,
        new.offsets,
        "decimal samples of a block guaranteed exact changed",
    )


def _split_errors(
    given: np.ndarray, new: Decoded, half_error: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Splits each block's half-scale max error into bulk-sample error and
    escaped-sample error.
    """
    bulk = half_error.copy()
    escaped = np.zeros_like(half_error)
    for block_idx in np.flatnonzero(new.escaped).tolist():
        first, end = int(new.offsets[block_idx]), int(new.offsets[block_idx + 1])
        with np.errstate(all="ignore"):
            error = np.abs(given[first:end] / 2 - new.values[first:end] / 2)
        error = np.where(
            np.isfinite(given[first:end]) & np.isfinite(new.values[first:end]),
            error,
            0.0,
        )
        which = new.escaped_samples[first:end]
        bulk[block_idx] = error[~which].max(initial=0.0)
        escaped[block_idx] = error[which].max(initial=0.0)
    return bulk, escaped


def _value_stats(
    given: np.ndarray, got: np.ndarray, offsets: np.ndarray
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
]:
    """Computes per-block half-scale max error, finite min/max/magnitude/count/mean, and
    non-finite mismatches.
    """
    num_blocks = offsets.shape[0] - 1
    half_error = np.zeros(num_blocks)
    lo = np.full(num_blocks, np.inf)
    hi = np.full(num_blocks, -np.inf)
    magnitude = np.zeros(num_blocks)
    count = np.zeros(num_blocks, np.int64)
    mean = np.zeros(num_blocks)
    bad = np.zeros(num_blocks, np.int64)
    first_bad = np.full(num_blocks, -1, np.int64)
    if num_blocks == 0:
        return half_error, lo, hi, magnitude, count, mean, bad, first_bad

    # Fast vectorized path when all given and decoded values are finite.
    if bool(np.isfinite(given).all()) and bool(np.isfinite(got).all()):
        sizes = np.diff(offsets)
        nonempty = sizes > 0
        starts = offsets[:-1][nonempty]
        if starts.size:
            half_err_all = np.abs(0.5 * got - 0.5 * given)
            half_error[nonempty] = np.maximum.reduceat(half_err_all, starts)
            lo[nonempty] = np.minimum.reduceat(given, starts)
            hi[nonempty] = np.maximum.reduceat(given, starts)
            count[nonempty] = sizes[nonempty]
            magnitude[nonempty] = np.maximum(-lo[nonempty], hi[nonempty])
            with np.errstate(over="ignore"):
                mean[nonempty] = np.add.reduceat(given, starts) / sizes[nonempty]
            overflowed = nonempty & ~np.isfinite(mean)
            for block_idx in np.flatnonzero(overflowed).tolist():
                first, end = int(offsets[block_idx]), int(offsets[block_idx + 1])
                mean[block_idx] = float(np.sum(given[first:end] / (end - first)))
        return half_error, lo, hi, magnitude, count, mean, bad, first_bad

    for block_idx in range(num_blocks):
        first, end = int(offsets[block_idx]), int(offsets[block_idx + 1])
        if first == end:
            continue
        x = given[first:end]
        y = got[first:end]
        x_fin = np.isfinite(x)
        y_fin = np.isfinite(y)
        if bool(x_fin.all()) and bool(y_fin.all()):
            half_error[block_idx] = float(np.max(np.abs(0.5 * y - 0.5 * x)))
            lo_val = float(x.min())
            hi_val = float(x.max())
            lo[block_idx] = lo_val
            hi[block_idx] = hi_val
            n = end - first
            count[block_idx] = n
            magnitude[block_idx] = max(-lo_val, hi_val)
            with np.errstate(over="ignore"):
                block_mean = float(x.mean())
            if not np.isfinite(block_mean):
                block_mean = float(np.sum(x / n))
            mean[block_idx] = block_mean
            continue
        both_fin = x_fin & y_fin
        if bool(both_fin.any()):
            half_error[block_idx] = float(
                np.max(np.abs(0.5 * y[both_fin] - 0.5 * x[both_fin]))
            )
        with np.errstate(invalid="ignore"):
            mismatch = (x_fin & ~y_fin) | (
                ~x_fin & ~((x == y) | (np.isnan(x) & np.isnan(y)))
            )
        bad_count = int(np.count_nonzero(mismatch))
        if bad_count:
            bad[block_idx] = bad_count
            first_bad[block_idx] = first + int(np.flatnonzero(mismatch)[0])
        xf = x[x_fin]
        n_fin = xf.shape[0]
        count[block_idx] = n_fin
        if n_fin > 0:
            lo_val = float(xf.min())
            hi_val = float(xf.max())
            lo[block_idx] = lo_val
            hi[block_idx] = hi_val
            magnitude[block_idx] = max(-lo_val, hi_val)
            with np.errstate(over="ignore"):
                block_mean = float(xf.mean())
            if not np.isfinite(block_mean):
                block_mean = float(np.sum(xf / n_fin))
            mean[block_idx] = block_mean
    return half_error, lo, hi, magnitude, count, mean, bad, first_bad


def _check_stats(
    found: list[Violation],
    result: EncodedGroup | UpdatedGroup,
    encoded: np.ndarray,
    count: np.ndarray,
    lo: np.ndarray,
    hi: np.ndarray,
    mean: np.ndarray,
    magnitude: np.ndarray,
) -> None:
    """Checks returned ``block_min``, ``block_max``, and ``block_mean`` for all encoded
    blocks.
    """
    blocks = np.flatnonzero(encoded)
    stats = [
        np.asarray(result.block_min),
        np.asarray(result.block_max),
        np.asarray(result.block_mean),
    ]
    if any(stat.shape != blocks.shape for stat in stats):
        found.append(
            Violation(
                "stats",
                -1,
                f"{[stat.shape for stat in stats]} statistics for "
                f"{blocks.shape[0]} blocks",
            )
        )
        return
    some = count[blocks] > 0
    expected = [np.where(some, lo[blocks], np.nan), np.where(some, hi[blocks], np.nan)]
    with np.errstate(invalid="ignore", over="ignore"):
        # Fastmath summation may reorder terms, causing up to 2 * count ULPs of rounding
        # error.
        mean_tolerance = 2.0 * count[blocks] * np.spacing(magnitude[blocks])
        mean_ok = np.where(
            some, np.abs(stats[2] - mean[blocks]) <= mean_tolerance, np.isnan(stats[2])
        )
    for name, stat, want in zip(
        ("block_min", "block_max"), stats[:2], expected, strict=True
    ):
        for pos in np.flatnonzero(
            ~((stat == want) | (np.isnan(stat) & np.isnan(want)))
        )[:MAX_REPORTED].tolist():
            found.append(
                Violation(
                    "stats",
                    int(blocks[pos]),
                    f"{name} {stat[pos]:.17g}, not {want[pos]:.17g}",
                )
            )
    for pos in np.flatnonzero(~mean_ok)[:MAX_REPORTED].tolist():
        want_mean = mean[blocks[pos]] if some[pos] else np.nan
        found.append(
            Violation(
                "stats",
                int(blocks[pos]),
                f"block_mean {stats[2][pos]:.17g}, not {want_mean:.17g}",
            )
        )


def _grid_bounds(new: Decoded) -> np.ndarray:
    """Computes each block's maximum allowed sample error implied by its stored grid
    metadata.
    """
    # Power-of-two and scaled grids allow half a grid step; unscaled decimal grids are
    # only accepted within a quarter step of the planned binary step (which is finer
    # than 10^p).
    decimal = (new.flags & BLOCK_FLAG_DECIMAL) != 0
    scaled = (new.flags & BLOCK_FLAG_SCALED) != 0
    with np.errstate(over="ignore"):
        base = np.where(
            decimal,
            10.0 ** np.clip(new.exponents, -22, 22),
            np.ldexp(1.0, np.clip(new.exponents, -1074, 1023)),
        )
    numerators, denominators = new.scales & 0xFFFF, new.scales >> 16
    step = np.where(scaled, base * numerators / np.maximum(denominators, 1), base)
    return np.asarray(np.where(decimal & ~scaled, step / 4, step / 2), dtype=np.float64)
