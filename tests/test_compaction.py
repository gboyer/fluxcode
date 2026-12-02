# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Garry Boyer
"""Tests for lossless container ops (split_tagged, concat), upsert, and contiguous_ranges."""

import numpy as np
import pytest

import signewton.codec
from signewton.codec import Params, SeriesInput, TimeBlockSizing
from signewton.codec._reference_decoder import decode_group as ref_decode_group

T0 = np.datetime64("2026-06-01T00:00:00", "ms")
MS = np.timedelta64(1, "ms")
SEC = np.timedelta64(1, "s")


def test_split_tagged_lossless_and_bit_identical():
    """split_tagged demuxes every series bit-identically without re-quantizing."""
    rng = np.random.default_rng(7)
    t_a = T0 + np.arange(250, dtype=np.int64) * 1000 * MS
    t_b = T0 + (np.cumsum(rng.integers(10, 500, 180)) * MS)
    t_c = np.empty(0, dtype="datetime64[ms]")

    x_a = np.round(20.0 + np.sin(np.arange(250) * 0.05), 2)
    x_a[10] = np.nan
    x_a[20] = -9999.0
    x_a[21] = -9999.0
    x_b = rng.normal(100.0, 2.5, 180)
    x_b[0] = np.inf
    x_b[50] = -np.inf
    x_c = np.empty(0, dtype=np.float64)

    inputs = {
        "TI-101": SeriesInput(x_a, t_a, [100, 0, 150], absolute_tolerance=0.0),
        "PI-202": SeriesInput(x_b, t_b, [90, 90], absolute_tolerance=0.1),
        "EMPTY": SeriesInput(x_c, t_c, []),
    }
    enc = signewton.codec.encode_tagged(inputs, order="shape")
    orig_series = signewton.codec.decode_group(enc.payload).series()

    # Full split keeping tags
    split = signewton.codec.split_tagged(enc.payload, keep_tag=True)
    assert set(split) == {"TI-101", "PI-202", "EMPTY"}
    for tag, payload in split.items():
        for dec_fn in (signewton.codec.decode_group, ref_decode_group):
            dec = dec_fn(payload)
            assert dec.tags == (tag,)
            np.testing.assert_array_equal(dec.values, orig_series[tag].values)
            np.testing.assert_array_equal(dec.times, orig_series[tag].times)
            np.testing.assert_array_equal(dec.block_sizes, orig_series[tag].block_sizes)

    # Subset split stripping tags
    sub = signewton.codec.split_tagged(
        enc.payload, tags=["PI-202", "TI-101"], keep_tag=False
    )
    assert list(sub) == ["PI-202", "TI-101"]
    for tag, payload in sub.items():
        dec = signewton.codec.decode_group(payload)
        assert dec.tags is None
        np.testing.assert_array_equal(dec.values, orig_series[tag].values)

    # Errors
    with pytest.raises(ValueError, match="unknown series tag"):
        signewton.codec.split_tagged(enc.payload, tags=["NOPE"])
    untagged = signewton.codec.encode_group(x_a, block_len=100, times=t_a).payload
    with pytest.raises(ValueError, match="untagged"):
        signewton.codec.split_tagged(untagged)


def test_concat_lossless_timed_and_untimed():
    """concat splices non-overlapping payloads bit-identically and rejects overlaps."""
    rng = np.random.default_rng(13)
    # 3 timed chunks of a tagged series with escapes and varying cadences
    chunks = []
    expected_vals, expected_times, expected_sizes = [], [], []
    base = T0
    for i in range(3):
        n = 120
        x = rng.normal(50.0 + i * 10, 0.5, n)
        if i == 1:
            x[5] = np.nan
            x[10] = 1e8
        t = base + np.arange(n, dtype=np.int64) * 1000 * MS
        base = t[-1] + 5000 * MS
        enc = signewton.codec.encode_blocks(
            x, [60, 60], times=t, tag="TI-101", absolute_tolerance=0.02
        )
        dec = signewton.codec.decode_group(enc.payload)
        chunks.append(enc.payload)
        expected_vals.append(dec.values)
        assert dec.times is not None
        expected_times.append(dec.times)
        expected_sizes.append(dec.block_sizes)

    combined = signewton.codec.concat(chunks)
    for dec_fn in (signewton.codec.decode_group, ref_decode_group):
        dec = dec_fn(combined)
        assert dec.tags == ("TI-101",)
        np.testing.assert_array_equal(dec.values, np.concatenate(expected_vals))
        np.testing.assert_array_equal(dec.times, np.concatenate(expected_times))
        np.testing.assert_array_equal(dec.block_sizes, np.concatenate(expected_sizes))

    # Out-of-order / overlapping timestamps rejected
    with pytest.raises(ValueError, match="non-overlapping"):
        signewton.codec.concat([chunks[1], chunks[0]])

    # Mixed tags rejected
    other = signewton.codec.encode_group(
        np.ones(10), block_len=10, times=T0 + np.arange(10) * SEC, tag="OTHER"
    ).payload
    with pytest.raises(ValueError, match="same tag"):
        signewton.codec.concat([chunks[0], other])

    # Untimed concat works too (also accepts bytearray and memoryview)
    u1 = signewton.codec.encode_group(np.arange(10.0), block_len=5).payload
    u2 = signewton.codec.encode_group(np.arange(10.0, 20.0), block_len=5).payload
    uc = signewton.codec.concat([bytearray(u1), memoryview(u2)])
    np.testing.assert_array_equal(
        signewton.codec.decode_group(uc).values, np.arange(20.0)
    )


def test_contiguous_ranges_inferred_and_explicit():
    """contiguous_ranges splits on gaps and pads outer boundaries."""
    # Two 1-second contiguous bursts separated by a 10-second gap
    t1 = T0 + np.arange(0, 5, dtype=np.int64) * 1000 * MS
    t2 = T0 + np.arange(15, 20, dtype=np.int64) * 1000 * MS
    t = np.concatenate([t1, t2])

    # Inferred cadence = 1000ms -> deadband = 500ms, max_gap = 2500ms
    ranges = signewton.codec.contiguous_ranges(t)
    assert ranges.shape == (2, 2)
    assert ranges[0, 0] == T0 - 500 * MS
    assert ranges[0, 1] == T0 + 4501 * MS
    assert ranges[1, 0] == T0 + 14500 * MS
    assert ranges[1, 1] == T0 + 19501 * MS

    # Explicit deadband=0, large max_gap merges both into one range
    merged = signewton.codec.contiguous_ranges(
        t, max_gap=np.timedelta64(20, "s"), deadband=np.timedelta64(0, "ms")
    )
    assert merged.shape == (1, 2)
    assert merged[0, 0] == t[0]
    assert merged[0, 1] == t[-1] + 1 * MS


def test_upsert_carries_untouched_blocks_losslessly_and_replaces_shifted_backfill():
    """upsert preserves untouched blocks verbatim and replaces shifted regions cleanly."""
    rng = np.random.default_rng(99)
    # 5 blocks of 60 seconds each (1 Hz), stored with a coarse tolerance (0.5)
    t_all = T0 + np.arange(300, dtype=np.int64) * 1000 * MS
    x_all = 20.0 + 5.0 * np.sin(np.arange(300) * 0.03) + rng.normal(0, 0.05, 300)
    base = signewton.codec.encode_blocks(
        x_all,
        [60, 60, 60, 60, 60],
        Params(noise_floor_sigma=0.0),
        times=t_all,
        tag="TI-101",
        absolute_tolerance=0.5,
    ).payload
    base_dec = signewton.codec.decode_group(base)

    # Shifted backfill in block 2 (t = 130s..149s shifted by +12ms)
    t_fix = T0 + (np.arange(130, 150, dtype=np.int64) * 1000 + 12) * MS
    x_fix = np.full(20, 42.0)
    ranges = signewton.codec.contiguous_ranges(t_fix)

    # Upsert with tight tolerance (0.0): untouched blocks 0, 1, 3, 4 MUST stay bit-identical
    # to their original coarse-quantized values!
    updated = signewton.codec.upsert(
        base,
        x_fix,
        t_fix,
        Params(noise_floor_sigma=0.0),
        delete_ranges=ranges,
        start_time=T0,
        end_time=T0 + 300 * SEC,
        block_sizing=TimeBlockSizing(preferred_size=60),
        absolute_tolerance=0.0,
    )
    assert updated.indices.tolist() == [2]
    assert updated.block_min.shape == (1,)
    assert updated.block_max.shape == (1,)
    assert updated.block_mean.shape == (1,)
    assert (
        updated.block_start_times is not None
        and updated.block_start_times.shape == (1,)
    )
    upd_dec = signewton.codec.decode_group(updated.payload)
    assert upd_dec.tags == ("TI-101",)
    # Blocks 0 & 1 (first 120 samples) and blocks 3 & 4 (last 120 samples) are untouched
    np.testing.assert_array_equal(upd_dec.values[:120], base_dec.values[:120])
    np.testing.assert_array_equal(upd_dec.values[-120:], base_dec.values[-120:])
    # Total sample count unchanged (20 shifted samples replaced 20 old samples, no interleaving!)
    assert upd_dec.values.size == 300
    assert upd_dec.times is not None
    # Verify the replacement samples took effect
    in_fix = (upd_dec.times >= t_fix[0]) & (upd_dec.times <= t_fix[-1])
    assert int(in_fix.sum()) == 20
    np.testing.assert_array_equal(upd_dec.values[in_fix], x_fix)

    # Out-of-bounds start_time / end_time rejected
    with pytest.raises(ValueError, match="start_time"):
        signewton.codec.upsert(base, [1.0], [T0 - 1 * MS], start_time=T0)
    with pytest.raises(ValueError, match="end_time"):
        signewton.codec.upsert(base, [1.0], [T0 + 300 * SEC], end_time=T0 + 300 * SEC)


def test_upsert_edge_cases():
    """Cover gap insertions, prefix/suffix appends, delete-all, time_unit checks,
    duplicate timestamps, and validation errors in upsert."""
    t_b0 = T0 + np.arange(0, 10, dtype=np.int64) * 1000 * MS
    t_b1 = T0 + np.arange(50, 60, dtype=np.int64) * 1000 * MS
    x_b0 = np.arange(10.0)
    x_b1 = np.arange(50.0, 60.0)
    base = signewton.codec.encode_blocks(
        np.concatenate([x_b0, x_b1]),
        [10, 10],
        times=np.concatenate([t_b0, t_b1]),
    ).payload
    base_dec = signewton.codec.decode_group(base)

    # 1. Insert strictly between two untouched blocks (both stay untouched & bit-identical)
    t_mid = T0 + np.array([25, 30], dtype=np.int64) * 1000 * MS
    x_mid = np.array([99.0, 100.0])
    out = signewton.codec.upsert(base, x_mid, t_mid, time_unit="ms")
    assert out.indices.tolist() == [1]
    assert out.block_min.tolist() == [99.0]
    assert out.block_max.tolist() == [100.0]
    dec = signewton.codec.decode_group(out.payload)
    assert dec.tags is None
    np.testing.assert_array_equal(dec.values[:10], base_dec.values[:10])
    np.testing.assert_array_equal(dec.values[10:12], x_mid)
    np.testing.assert_array_equal(dec.values[12:], base_dec.values[10:])

    # 2. Insert strictly before all blocks and strictly after all blocks
    t_pre = T0 - np.array([10, 5], dtype=np.int64) * 1000 * MS
    out_pre = signewton.codec.upsert(base, [-2.0, -1.0], t_pre)
    assert out_pre.indices.tolist() == [0]
    assert signewton.codec.decode_group(out_pre.payload).values[:2].tolist() == [
        -2.0,
        -1.0,
    ]

    t_post = T0 + np.array([100, 105], dtype=np.int64) * 1000 * MS
    out_post = signewton.codec.upsert(base, [200.0, 205.0], t_post)
    assert out_post.indices.tolist() == [2]
    assert signewton.codec.decode_group(out_post.payload).values[-2:].tolist() == [
        200.0,
        205.0,
    ]

    # 3. Delete all samples -> empty valid timed group
    empty_out = signewton.codec.upsert(
        base,
        [],
        np.empty(0, dtype="datetime64[ms]"),
        delete_ranges=(T0 - 1 * SEC, T0 + 200 * SEC),
    )
    empty_dec = signewton.codec.decode_group(empty_out.payload)
    assert empty_dec.values.size == 0 and empty_dec.times is not None

    # 4. No-op upsert (no samples, non-intersecting delete_ranges) returns payload unchanged
    noop = signewton.codec.upsert(
        base,
        [],
        np.empty(0, dtype="datetime64[ms]"),
        delete_ranges=(T0 + 500 * SEC, T0 + 600 * SEC),
    )
    assert noop.payload == base and noop.indices.size == 0

    # 5. Validation errors: NaT, time_error > 0 with samples, bad block_sizing, end < start
    with pytest.raises(ValueError, match="NaT"):
        signewton.codec.upsert(base, [1.0], np.array([np.datetime64("NaT", "ms")]))
    with pytest.raises(ValueError, match="time_error"):
        signewton.codec.upsert(base, [1.0], [t_mid[0]], Params(time_error=0.1))
    with pytest.raises(ValueError, match="block_len"):
        signewton.codec.upsert(
            base, [], np.empty(0, dtype="datetime64[ms]"), block_sizing=0
        )
    with pytest.raises(ValueError, match="end_time"):
        signewton.codec.upsert(
            base,
            [],
            np.empty(0, dtype="datetime64[ms]"),
            start_time=T0 + 10 * SEC,
            end_time=T0,
        )


def test_sizing_and_contiguous_ranges_validation():
    """Cover NaT, non-positive durations, negative deadband, 2D input, pre-1970, and
    int64 extreme spans in time_block_sizes and contiguous_ranges."""
    nat = np.array([np.datetime64("NaT", "ms")])
    with pytest.raises(ValueError, match="NaT"):
        signewton.codec.time_block_sizes(nat)
    with pytest.raises(ValueError, match="NaT"):
        signewton.codec.contiguous_ranges(nat)

    t = T0 + np.arange(5, dtype=np.int64) * 1000 * MS
    with pytest.raises(ValueError, match="positive"):
        signewton.codec.time_block_sizes(t, TimeBlockSizing(preferred_durations=[0]))
    with pytest.raises(ValueError, match="positive"):
        signewton.codec.time_block_sizes(
            t, TimeBlockSizing(preferred_durations=[np.timedelta64(-1, "s")])
        )
    with pytest.raises(ValueError, match="positive"):
        signewton.codec.contiguous_ranges(t, max_gap=0)
    with pytest.raises(ValueError, match="non-negative"):
        signewton.codec.contiguous_ranges(t, deadband=-1)
    with pytest.raises(ValueError, match="1-D"):
        signewton.codec.time_block_sizes(t.reshape(1, 5))
    with pytest.raises(ValueError, match="1-D"):
        signewton.codec.contiguous_ranges(t.reshape(1, 5))

    # Pre-1970 negative timestamps work cleanly
    t_pre = np.datetime64("1965-01-01T00:00:00", "s") + np.arange(
        120, dtype=np.int64
    ).astype("timedelta64[s]")
    assert int(signewton.codec.time_block_sizes(t_pre).sum()) == 120

    # Wide span > INT64_MAX does not overflow unsigned diff in contiguous_ranges
    wide = np.array([-(5 * 10**18), 5 * 10**18], dtype=np.int64)
    r_wide = signewton.codec.contiguous_ranges(
        wide, max_gap=1000, deadband=0, time_unit="ns"
    )
    assert r_wide.shape == (2, 2)

    # INT64_MAX cannot form a half-open int64 range
    with pytest.raises(ValueError, match="INT64_MAX"):
        signewton.codec.contiguous_ranges(
            np.array([np.iinfo(np.int64).max], dtype=np.int64), time_unit="ns"
        )

    # Empty & 1-sample inputs
    assert (
        signewton.codec.time_block_sizes(np.empty(0, dtype="datetime64[ms]")).size == 0
    )
    assert (
        signewton.codec.time_block_sizes(
            np.empty(0, dtype="datetime64[s]"),
            TimeBlockSizing(preferred_durations=[np.timedelta64(500, "ms")]),
        ).size
        == 0
    )
    assert signewton.codec.contiguous_ranges(
        np.empty(0, dtype="datetime64[ms]")
    ).shape == (
        0,
        2,
    )
    r1 = signewton.codec.contiguous_ranges(np.array([T0]))
    assert r1.shape == (1, 2) and r1[0, 0] == T0 and r1[0, 1] == T0 + 1 * MS
    # Invalid block_sizing rejected even on empty series in encode_tagged
    with pytest.raises(ValueError, match="block_len"):
        signewton.codec.encode_tagged(
            {"E": SeriesInput([], np.empty(0, dtype="datetime64[ms]"))},
            block_sizing=0,
        )
