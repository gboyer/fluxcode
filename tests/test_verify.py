# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Garry Boyer
"""fluxcode.verify: every API call's result passes, and a result that breaks a guarantee is caught
by the check meant for it. The fuzz tests (test_fuzz.py) run it on random data."""

from dataclasses import replace

import numpy as np
import pytest

import fluxcode
from fluxcode import Params, verify

SIZING = fluxcode.TimeBlockSizing(
    preferred_durations=(np.timedelta64(500, "ms"),), preferred_size=500
)
"""Time blocks of 500 ms, over the 5 s of ticks below."""


@pytest.fixture(scope="module")
def series():
    rng = np.random.default_rng(0)
    x = np.cumsum(rng.normal(size=5000))
    x[17] = np.nan
    x[4000] = -np.inf
    ticks = (
        np.maximum.accumulate(
            np.arange(5000) * 1_000_000 + rng.integers(-20_000, 20_000, 5000)
        )
        + 100_000
    )
    return x, ticks.astype(np.int64)


def checks(violations):
    return {violation.check for violation in violations}


def test_every_call_passes(series):
    x, t = series
    params = Params(time_error=0.05)
    result = fluxcode.encode_group(x, block_len=1000)
    assert verify.encode_group(result, x, block_len=1000) == []
    assert verify.fixed_point(result.payload) == []
    result = fluxcode.encode_group(x, params, times=t, time_unit="ns", block_len=1000)
    assert (
        verify.encode_group(result, x, params, times=t, time_unit="ns", block_len=1000)
        == []
    )
    result = fluxcode.encode_blocks(x, [1000, 0, 7, 3993])
    assert verify.encode_blocks(result, x, [1000, 0, 7, 3993]) == []
    series_result = fluxcode.encode(x, block_len=100, blocks_per_group=7)
    assert verify.encode(series_result, x, block_len=100, blocks_per_group=7) == []
    timed_sizes = fluxcode.time_block_sizes(t, SIZING, time_unit="ns")
    timed = fluxcode.encode_blocks(x, timed_sizes, params, times=t, time_unit="ns")
    assert (
        verify.encode_blocks(timed, x, timed_sizes, params, times=t, time_unit="ns")
        == []
    )
    assert verify.fixed_point(timed.payload, params) == []
    ranges = (int(t[100]), int(t[300]))
    upserted = fluxcode.upsert(
        timed.payload,
        x[:10] + 1,
        t[:10] + 1,
        delete_ranges=ranges,
        block_sizing=SIZING,
        time_unit="ns",
    )
    assert (
        verify.upsert(
            upserted,
            timed.payload,
            x[:10] + 1,
            t[:10] + 1,
            delete_ranges=ranges,
            block_sizing=SIZING,
            time_unit="ns",
        )
        == []
    )
    group = fluxcode.encode_group(x, block_len=1000).payload
    blocks = {1: x[:300], 7: x[:5]}
    assert verify.update(fluxcode.update(group, blocks), group, blocks) == []


def test_wrong_statistics(series):
    x, _ = series
    result = fluxcode.encode_group(x, block_len=1000)
    assert checks(
        verify.encode_group(
            replace(result, block_min=result.block_min - 1), x, block_len=1000
        )
    ) == {"stats"}
    assert checks(
        verify.encode_group(
            replace(result, block_mean=result.block_mean * (1 + 1e-9)),
            x,
            block_len=1000,
        )
    ) == {"stats"}
    assert checks(
        verify.encode_group(
            replace(result, block_max=result.block_max[:2]), x, block_len=1000
        )
    ) == {"stats"}


def test_values_off_their_grid(series):
    x, _ = series
    moved = fluxcode.encode_group(x + 0.01, block_len=1000)
    found = checks(
        verify.encode_group(
            replace(
                moved,
                block_min=moved.block_min - 0.01,
                block_max=moved.block_max - 0.01,
                block_mean=moved.block_mean - 0.01,
            ),
            x,
            block_len=1000,
        )
    )
    assert found == {
        "step_bound"
    }  # 0.01 is within range / 63.5 (and the noise floor may coarsen these blocks)


def test_coarser_than_the_params(series):
    x, _ = series
    coarse = fluxcode.encode_group(
        x, Params(min_quantize_bits=1, max_quantize_bits=3), block_len=1000
    )
    assert {"range_bound", "fine_bound"} <= checks(
        verify.encode_group(coarse, x, Params(noise_floor_sigma=0), block_len=1000)
    )


def test_decimals_changed():
    rng = np.random.default_rng(2)
    x = np.round(100 + np.cumsum(rng.normal(size=3000)) * 0.05, 2)
    off = Params(noise_floor_sigma=0)
    assert (
        verify.encode_group(
            fluxcode.encode_group(x, off, block_len=1000),
            x,
            off,
            decimals=2,
            block_len=1000,
        )
        == []
    )
    # Stored on a power-of-two grid (encoded at 8 bits, checked as 16, where cents are exact)
    coarse = fluxcode.encode_group(
        x, Params(noise_floor_sigma=0, max_quantize_bits=8), block_len=1000
    )
    assert "decimal" in checks(
        verify.encode_group(coarse, x, off, decimals=2, block_len=1000)
    )
    # Where exactness isn't guaranteed, not checked: cents noisier than 1/f steps under the noise floor
    noisy = np.round(100 + 0.1 * rng.normal(size=1000), 2)
    result = fluxcode.encode_group(noisy, block_len=1000)
    assert not np.array_equal(fluxcode.decode_group(result.payload).values, noisy)
    assert verify.encode_group(result, noisy, decimals=2, block_len=1000) == []
    # ... nor samples that aren't decimals of the places given
    assert verify.encode_group(
        coarse, x, off, decimals=1, block_len=1000
    ) == verify.encode_group(coarse, x, off, block_len=1000)


def test_lost_non_finite_values(series):
    x, _ = series
    finite = np.nan_to_num(x, nan=0.0, neginf=0.0)
    result = fluxcode.encode_group(finite, block_len=1000)
    assert "nonfinite" in checks(verify.encode_group(result, x, block_len=1000))


def test_wrong_layout(series):
    x, _ = series
    result = fluxcode.encode_group(x, block_len=500)
    assert checks(verify.encode_group(result, x, block_len=1000)) == {"layout"}
    assert checks(
        verify.encode_group(replace(result, payload=b"junk"), x, block_len=1000)
    ) == {"decode"}


def test_times(series):
    x, t = series
    shifted = fluxcode.encode_group(x, times=t + 1, time_unit="ns", block_len=1000)
    assert checks(
        verify.encode_group(shifted, x, times=t, time_unit="ns", block_len=1000)
    ) == {"times"}
    # Rounded much further than time_error allows (to 0.5 of an interval)
    rough = fluxcode.encode_group(
        x, Params(time_error=0.5), times=t, time_unit="ns", block_len=1000
    )
    assert checks(
        verify.encode_group(
            rough, x, Params(time_error=0.01), times=t, time_unit="ns", block_len=1000
        )
    ) == {"time_error"}


def test_update_touching_other_blocks(series):
    x, _ = series
    group = fluxcode.encode_group(x, block_len=1000).payload
    blocks = {1: x[:300]}
    result = fluxcode.update(group, blocks)
    # Every block re-encoded coarser: the untouched ones changed
    decoded = fluxcode.decode_group(result.payload)
    coarser = fluxcode.encode_blocks(
        decoded.values, decoded.block_sizes, Params(max_quantize_bits=8)
    ).payload
    assert "untouched" in checks(
        verify.update(replace(result, payload=coarser), group, blocks)
    )
    assert checks(
        verify.update(replace(result, indices=np.array([0, 1])), group, blocks)
    ) == {"layout"}


def test_upsert_losing_a_sample(series):
    x, t = series
    timed = fluxcode.encode_blocks(
        x, fluxcode.time_block_sizes(t, SIZING, time_unit="ns"), times=t, time_unit="ns"
    )
    new_values, new_ticks = x[:10] + 1, t[:10] + 1
    dropped = fluxcode.upsert(
        timed.payload,
        new_values[:-1],
        new_ticks[:-1],
        block_sizing=SIZING,
        time_unit="ns",
    )
    assert "layout" in checks(
        verify.upsert(
            dropped,
            timed.payload,
            new_values,
            new_ticks,
            block_sizing=SIZING,
            time_unit="ns",
        )
    )


def test_kept_samples_moved(series):
    """A kept sample that moves on a grid holding its point is a step away: past the step bound."""
    x, t = series
    timed = fluxcode.encode_blocks(
        x, fluxcode.time_block_sizes(t, SIZING, time_unit="ns"), times=t, time_unit="ns"
    )
    result = fluxcode.upsert(
        timed.payload, x[:1] + 1, t[:1] + 1, block_sizing=SIZING, time_unit="ns"
    )
    decoded = fluxcode.decode_group(result.payload)
    nudged = decoded.values.copy()
    nudged[200] += 0.01
    forged = fluxcode.encode_blocks(nudged, decoded.block_sizes, times=decoded.times)
    found = verify.upsert(
        replace(result, payload=forged.payload),
        timed.payload,
        x[:1] + 1,
        t[:1] + 1,
        block_sizing=SIZING,
        time_unit="ns",
    )
    assert [(violation.check, violation.block) for violation in found] == [
        ("step_bound", 0)
    ]


def test_fixed_point_skips_a_target(series):
    x, _ = series
    params = Params(target_bits_per_sample=6.0)
    assert (
        verify.fixed_point(
            fluxcode.encode_group(x, params, block_len=1000).payload, params
        )
        == []
    )


def test_violation_reads(series):
    x, _ = series
    result = fluxcode.encode_group(x, block_len=1000)
    (violation, *_) = verify.encode_group(
        replace(result, block_min=result.block_min - 1), x, block_len=1000
    )
    assert str(violation).startswith("stats: block 0: block_min ")
