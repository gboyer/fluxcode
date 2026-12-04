# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Garry Boyer
"""signewton.codec.verify: every API call's result passes, and a result that breaks a guarantee is caught
by the check meant for it. The fuzz tests (test_fuzz.py) run it on random data."""

from dataclasses import replace

import numpy as np
import pytest

import signewton.codec
from signewton.codec import Params, verify

SIZING = signewton.codec.TimeBlockSizing(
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
    result = signewton.codec.encode_group(x, block_len=1000)
    assert verify.encode_group(result, x, block_len=1000) == []
    assert verify.fixed_point(result.payload) == []
    result = signewton.codec.encode_group(
        x, params, times=t, time_unit="ns", block_len=1000
    )
    assert (
        verify.encode_group(result, x, params, times=t, time_unit="ns", block_len=1000)
        == []
    )
    result = signewton.codec.encode_blocks(x, [1000, 0, 7, 3993])
    assert verify.encode_blocks(result, x, [1000, 0, 7, 3993]) == []
    series_result = signewton.codec.encode(x, block_len=100, blocks_per_group=7)
    assert verify.encode(series_result, x, block_len=100, blocks_per_group=7) == []
    timed_sizes = signewton.codec.time_block_sizes(t, SIZING, time_unit="ns")
    timed = signewton.codec.encode_blocks(
        x, timed_sizes, params, times=t, time_unit="ns"
    )
    assert (
        verify.encode_blocks(timed, x, timed_sizes, params, times=t, time_unit="ns")
        == []
    )
    assert verify.fixed_point(timed.payload, params) == []
    ranges = (int(t[100]), int(t[300]))
    upserted = signewton.codec.upsert(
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
    group = signewton.codec.encode_group(x, block_len=1000).payload
    blocks = {1: x[:300], 7: x[:5]}
    assert verify.update(signewton.codec.update(group, blocks), group, blocks) == []


def test_wrong_statistics(series):
    x, _ = series
    result = signewton.codec.encode_group(x, block_len=1000)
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
    moved = signewton.codec.encode_group(x + 0.01, block_len=1000)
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
    coarse = signewton.codec.encode_group(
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
            signewton.codec.encode_group(x, off, block_len=1000),
            x,
            off,
            decimals=2,
            block_len=1000,
        )
        == []
    )
    # Stored on a power-of-two grid (encoded at 8 bits, checked as 16, where cents are exact)
    coarse = signewton.codec.encode_group(
        x, Params(noise_floor_sigma=0, max_quantize_bits=8), block_len=1000
    )
    assert "decimal" in checks(
        verify.encode_group(coarse, x, off, decimals=2, block_len=1000)
    )
    # Where exactness isn't guaranteed, not checked: cents noisier than 1/f steps under the noise floor
    noisy = np.round(100 + 0.1 * rng.normal(size=1000), 2)
    result = signewton.codec.encode_group(noisy, block_len=1000)
    assert not np.array_equal(
        signewton.codec.decode_group(result.payload).values, noisy
    )
    assert verify.encode_group(result, noisy, decimals=2, block_len=1000) == []
    # ... nor samples that aren't decimals of the places given
    assert verify.encode_group(
        coarse, x, off, decimals=1, block_len=1000
    ) == verify.encode_group(coarse, x, off, block_len=1000)


def test_lost_non_finite_values(series):
    x, _ = series
    finite = np.nan_to_num(x, nan=0.0, neginf=0.0)
    result = signewton.codec.encode_group(finite, block_len=1000)
    assert "nonfinite" in checks(verify.encode_group(result, x, block_len=1000))


def test_wrong_layout(series):
    x, _ = series
    result = signewton.codec.encode_group(x, block_len=500)
    assert checks(verify.encode_group(result, x, block_len=1000)) == {"layout"}
    assert checks(
        verify.encode_group(replace(result, payload=b"junk"), x, block_len=1000)
    ) == {"decode"}


def test_times(series):
    x, t = series
    shifted = signewton.codec.encode_group(
        x, times=t + 1, time_unit="ns", block_len=1000
    )
    assert checks(
        verify.encode_group(shifted, x, times=t, time_unit="ns", block_len=1000)
    ) == {"times"}
    # Rounded much further than time_error allows (to 0.5 of an interval)
    rough = signewton.codec.encode_group(
        x, Params(time_error=0.5), times=t, time_unit="ns", block_len=1000
    )
    assert checks(
        verify.encode_group(
            rough, x, Params(time_error=0.01), times=t, time_unit="ns", block_len=1000
        )
    ) == {"time_error"}


def test_update_touching_other_blocks(series):
    x, _ = series
    group = signewton.codec.encode_group(x, block_len=1000).payload
    blocks = {1: x[:300]}
    result = signewton.codec.update(group, blocks)
    # Every block re-encoded coarser: the untouched ones changed
    decoded = signewton.codec.decode_group(result.payload)
    coarser = signewton.codec.encode_blocks(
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
    timed = signewton.codec.encode_blocks(
        x,
        signewton.codec.time_block_sizes(t, SIZING, time_unit="ns"),
        times=t,
        time_unit="ns",
    )
    new_values, new_ticks = x[:10] + 1, t[:10] + 1
    dropped = signewton.codec.upsert(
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
    timed = signewton.codec.encode_blocks(
        x,
        signewton.codec.time_block_sizes(t, SIZING, time_unit="ns"),
        times=t,
        time_unit="ns",
    )
    result = signewton.codec.upsert(
        timed.payload, x[:1] + 1, t[:1] + 1, block_sizing=SIZING, time_unit="ns"
    )
    decoded = signewton.codec.decode_group(result.payload)
    nudged = decoded.values.copy()
    nudged[200] += 0.01
    forged = signewton.codec.encode_blocks(
        nudged, decoded.block_sizes, times=decoded.times
    )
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
            signewton.codec.encode_group(x, params, block_len=1000).payload, params
        )
        == []
    )


def test_violation_reads(series):
    x, _ = series
    result = signewton.codec.encode_group(x, block_len=1000)
    (violation, *_) = verify.encode_group(
        replace(result, block_min=result.block_min - 1), x, block_len=1000
    )
    assert str(violation).startswith("stats: block 0: block_min ")


# ======================================================================================
# encode_tagged: the default time sizing, and results whose layout doesn't match
# ======================================================================================


@pytest.fixture(scope="module")
def tagged():
    """Three series on different clocks, divided by the default TimeBlockSizing: 1 Hz over
    3 hours (crosses 1 h buckets), a 20 Hz burst, and sparse events with a long gap."""
    rng = np.random.default_rng(3)
    start = np.datetime64("2026-11-29T22:47:13", "ms")
    slow_t = start + np.arange(10_800) * np.timedelta64(1, "s")
    burst_t = start + np.sort(rng.integers(0, 120_000, 2_400)) * np.timedelta64(1, "ms")
    event_t = np.sort(
        np.concatenate(
            [
                start + rng.integers(0, 600_000, 300) * np.timedelta64(1, "ms"),
                start
                + rng.integers(86_400_000, 90_000_000, 50) * np.timedelta64(1, "ms"),
            ]
        )
    )
    series = {
        "slow": signewton.codec.SeriesInput(np.cumsum(rng.normal(size=10_800)), slow_t),
        "burst": signewton.codec.SeriesInput(
            np.round(rng.normal(size=2_400), 2), burst_t
        ),
        "event": signewton.codec.SeriesInput(rng.normal(size=350) * 1e3, event_t),
    }
    return series, signewton.codec.encode_tagged(series, order="input")


def test_tagged_default_time_sizing(tagged):
    """verify.encode_tagged divides series without block_sizes with its own NumPy sizing, so
    it disagrees if Rust's epoch-aligned sizing changes."""
    series, result = tagged
    assert verify.encode_tagged(result, series, order="input") == []
    for order in ("shape", "tag"):
        other = signewton.codec.encode_tagged(series, order=order)
        assert verify.encode_tagged(other, series, order=order) == []
    # Encoded with one sizing, checked against another.
    assert checks(
        verify.encode_tagged(
            result,
            series,
            block_sizing=signewton.codec.TimeBlockSizing(preferred_size=50),
            order="input",
        )
    ) == {"layout"}


def test_tagged_wrong_layout(tagged):
    series, result = tagged
    assert result.tags == ("slow", "burst", "event")
    assert result.series_block_counts is not None

    def found(bad, of=series, **kwargs):
        return checks(verify.encode_tagged(bad, of, order="input", **kwargs))

    assert found(replace(result, tags=("burst", "slow", "event"))) == {"layout"}
    counts = result.series_block_counts.copy()
    counts[0] += 1
    assert found(replace(result, series_block_counts=counts)) == {"layout"}
    assert found(result, of={**series, "more": series["event"]}) == {"layout"}
    assert found(result, of={k: series[k] for k in ("slow", "burst")}) == {"layout"}
    # Stored in input order, so neither tag nor (here) shape order holds.
    assert checks(verify.encode_tagged(result, series, order="tag")) == {"layout"}
    # Times given in a coarser unit than stored.
    coarse = {
        tag: signewton.codec.SeriesInput(
            item.values, item.times.astype("datetime64[s]")
        )
        for tag, item in series.items()
    }
    assert found(result, of=coarse) == {"layout"}


def test_tagged_wrong_block_start_times(tagged):
    series, result = tagged
    starts = result.block_start_times
    assert starts is not None
    assert checks(
        verify.encode_tagged(
            replace(result, block_start_times=starts + np.timedelta64(1, "ms")),
            series,
            order="input",
        )
    ) == {"stats"}
    assert checks(
        verify.encode_tagged(
            replace(result, block_start_times=starts.astype("datetime64[us]")),
            series,
            order="input",
        )
    ) == {"stats"}
    assert checks(
        verify.encode_tagged(
            replace(result, block_start_times=None), series, order="input"
        )
    ) == {"stats"}


def test_tagged_values_moved(tagged):
    """A value moved past its bound in one series is reported, at that series' block."""
    series, result = tagged
    values = np.array(series["burst"].values, dtype=np.float64)
    values[5] += 1.0
    moved = {
        **series,
        "burst": signewton.codec.SeriesInput(values, series["burst"].times),
    }
    violations = verify.encode_tagged(result, moved, order="input")
    assert (
        {"range_bound", "step_bound", "stats"} >= checks(violations) >= {"step_bound"}
    )
    slow_blocks = int(result.series_block_counts[0])
    assert all(v.block >= slow_blocks for v in violations if v.block >= 0)


@pytest.mark.parametrize("seed", range(4))
def test_reference_time_sizing_matches_rust(seed):
    """verify's NumPy time sizing against Rust's on adversarial clocks: duplicate ticks over
    max_block_len (fallback halving and splitting), pre-epoch ticks, durations that don't
    divide each other, and log-ratio ties."""
    from signewton.codec._verify_times import ref_ticks_to_block_sizes

    units: dict[signewton.codec.TimeUnit, int] = {"s": 1, "ms": 2, "us": 3, "ns": 4}
    rng = np.random.default_rng([seed, 2026])
    for case in range(400):
        n = int(rng.integers(1, 400))
        kind = case % 6
        if kind == 0:
            gaps = rng.integers(0, 3, n)
        elif kind == 1:
            gaps = rng.integers(0, 1000, n)
        elif kind == 2:
            gaps = np.where(rng.random(n) < 0.9, 0, rng.integers(1, 10**6, n))
        elif kind == 3:
            gaps = rng.geometric(0.01, n)
        elif kind == 4:
            gaps = np.full(n, int(rng.integers(1, 50)))
        else:
            gaps = np.zeros(n, np.int64)
        start = int(rng.integers(-(10**6), 10**6)) * int(
            rng.choice([1, 7, 1000, 10**9])
        )
        ticks = (start + np.cumsum(gaps)).astype(np.int64)
        unit = list(units)[int(rng.integers(0, 4))]
        durations = [
            int(d)
            for d in rng.choice(
                [1, 2, 3, 5, 7, 10, 64, 100, 1000, 4096, 10**6], int(rng.integers(1, 5))
            )
        ]
        sizing = signewton.codec.TimeBlockSizing(
            preferred_size=int(rng.integers(1, 300)),
            preferred_durations=durations,
            max_block_len=int(rng.integers(1, 200)),
        )
        got = signewton.codec.time_block_sizes(ticks, sizing, time_unit=unit)
        want = ref_ticks_to_block_sizes(ticks, units[unit], sizing)
        assert np.array_equal(got, want), (seed, case, sizing)
        assert int(got.sum()) == n and int(got.min()) >= 1
        assert int(got.max()) <= sizing.max_block_len


def test_16_bit_bound_is_the_index_budget():
    """At 16 bits the grid holds 65,535 steps, not 2^16. Endpoints rounding outward (0.12 down,
    16,383.99 up) need 65,536 quarter steps, so a range of 16,383.87 gets step 1/2, and a sample
    on a tie (1.25) moves a quarter: over range / (2^16 - 1/2), within range / 65,535. Found by
    the roundtrip fuzzer; verify used to report it."""
    x = np.linspace(0.12, 16383.99, 43)  # spread: no outlier to escape
    x[1] = 1.25
    params = Params(
        min_quantize_bits=15, max_quantize_bits=16, noise_floor_sigma=0, grids="binary"
    )
    result = signewton.codec.encode_blocks(x, [43], params)
    error = np.abs(signewton.codec.decode_group(result.payload).values - x).max()
    span = 16383.99 - 0.12
    assert span / 65535.5 < error <= span / 65535
    assert verify.encode_blocks(result, x, [43], params) == []
