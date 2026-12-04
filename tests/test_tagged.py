# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Garry Boyer
"""Tagged (multi-series) block groups: round trips, lazy views, time blocks, validation."""

from collections.abc import Mapping

import numpy as np
import pytest
import zstandard

import signewton.codec
from signewton.codec import _format, _group, verify
from signewton.codec._reference_decoder import decode_group as ref_decode_group

NS = 1_000_000_000
T0 = 1_790_035_200 * NS


def _plant(num_series: int = 12, seed: int = 0):
    """Mixed sensors: temperature, pressure, flow, vibration, status; overlapping times."""
    rng = np.random.default_rng(seed)
    series, sizes, times = {}, {}, {}
    for i in range(num_series):
        kind = ["TI", "PIC", "FI", "VIB", "XV"][i % 5]
        n_blocks = int(rng.integers(1, 4))
        block = [int(rng.integers(0, 300)) for _ in range(n_blocks)]
        n = sum(block)
        if kind == "TI":
            x = np.round(60 + np.cumsum(rng.normal(0, 0.05, n)), 2)
        elif kind == "PIC":
            x = np.round(5 + 0.1 * rng.normal(size=n), 3)
        elif kind == "FI":
            x = np.round(rng.uniform(800, 3200, 1)[0] + rng.normal(0, 12, n)) * (
                500 / 4095
            )
        elif kind == "VIB":
            x = rng.normal(0, 0.3, n)
            if n:
                x[n // 2] = np.nan
        else:
            x = (np.arange(n) // 50 % 2).astype(float)
        # irregular, overlapping across series, some duplicates
        dt = rng.integers(0, 3, n) * NS
        t = T0 + int(rng.integers(0, 100)) * NS + np.cumsum(dt)
        tag = f"PLANT1.U{i % 3}.{kind}-{100 + i}A.PV"
        series[tag], sizes[tag], times[tag] = x, block, t.view("datetime64[ns]")
    return series, sizes, times


def _inputs(series, sizes, times, tolerances=None):
    return {
        tag: signewton.codec.SeriesInput(
            series[tag],
            times[tag],
            sizes[tag],
            absolute_tolerance=0.0 if tolerances is None else tolerances[tag],
        )
        for tag in series
    }


def _check(series, sizes, times, decoded, tolerances=None):
    """Each series decodes exactly as it does encoded alone (blocks are independent)."""
    split = decoded.series()
    assert set(split) == set(series)
    for tag, part in split.items():
        tol = 0.0 if tolerances is None else tolerances[tag]
        alone = signewton.codec.decode_group(
            signewton.codec.encode_blocks(
                series[tag],
                sizes[tag],
                times=None if times is None else times[tag],
                absolute_tolerance=tol,
            ).payload
        )
        assert part.block_sizes.tolist() == list(sizes[tag])
        np.testing.assert_array_equal(part.values, alone.values)
        if times is not None:
            np.testing.assert_array_equal(part.times, times[tag])


@pytest.mark.parametrize("order", ["shape", "tag", "input"])
def test_round_trip_rust_and_reference(order):
    series, sizes, times = _plant()
    enc = signewton.codec.encode_tagged(_inputs(series, sizes, times), order=order)
    if order == "input":
        assert enc.tags == tuple(series)
    assert enc.tags is not None and enc.series_block_counts is not None
    if order == "tag":
        assert list(enc.tags) == sorted(series, key=str.encode)
    for decode in (signewton.codec.decode_group, ref_decode_group):
        dec = decode(enc.payload)
        assert dec.tags == enc.tags and dec.series_block_counts is not None
        assert dec.series_block_counts.tolist() == enc.series_block_counts.tolist()
        _check(series, sizes, times, dec)
    rust, ref = signewton.codec.decode_group(enc.payload), ref_decode_group(enc.payload)
    np.testing.assert_array_equal(rust.values, ref.values)
    np.testing.assert_array_equal(rust.times, ref.times)


def test_per_series_absolute_tolerance():
    """Each SeriesInput applies its own absolute_tolerance independently."""
    rng = np.random.default_rng(42)
    t = (T0 + np.arange(1000) * NS).view("datetime64[ns]")
    temp = 20.0 + 0.5 * np.sin(np.arange(1000) / 40.0) + rng.normal(0, 0.005, 1000)
    press = 1000.0 + 50.0 * np.sin(np.arange(1000) / 30.0) + rng.normal(0, 0.5, 1000)
    inputs = {
        "TI-101": signewton.codec.SeriesInput(temp, t, [1000], absolute_tolerance=0.2),
        "PI-202": signewton.codec.SeriesInput(
            press, t, [1000], absolute_tolerance=10.0
        ),
        "EXACT": signewton.codec.SeriesInput(
            np.round(temp, 2), t, [1000], absolute_tolerance=0.0
        ),
    }
    params = signewton.codec.Params(noise_floor_sigma=0.0)
    enc = signewton.codec.encode_tagged(inputs, params, order="input")
    assert verify.encode_tagged(enc, inputs, params, order="input") == []
    assert (
        verify.fixed_point(
            enc.payload,
            params,
            absolute_tolerance={k: v.absolute_tolerance for k, v in inputs.items()},
        )
        == []
    )
    split = signewton.codec.decode_group(enc.payload).series()
    assert np.abs(split["TI-101"].values - temp).max() <= 0.2 + 1e-12
    assert np.abs(split["PI-202"].values - press).max() <= 10.0 + 1e-12
    np.testing.assert_array_equal(split["EXACT"].values, np.round(temp, 2))
    # Matches standalone encoding with each series' own tolerance
    for tag, item in inputs.items():
        alone = signewton.codec.decode_group(
            signewton.codec.encode_blocks(
                item.values,
                [1000],
                params,
                times=item.times,
                absolute_tolerance=item.absolute_tolerance,
            ).payload
        )
        np.testing.assert_array_equal(split[tag].values, alone.values)


def test_single_tagged_series_keeps_its_tag_and_updates():
    x = np.round(np.random.default_rng(1).normal(20, 1, 500), 1)
    t = (T0 + np.arange(500) * NS).view("datetime64[ns]")
    enc = signewton.codec.encode_group(x, block_len=100, times=t, tag="TI-123A")
    assert enc.tags == ("TI-123A",)
    dec = signewton.codec.decode_group(enc.payload)
    assert dec.tags == ("TI-123A",) and ref_decode_group(enc.payload).tags == dec.tags
    np.testing.assert_array_equal(dec.values, x)
    # encode_blocks with tag= also produces a 1-series tagged group
    enc_blk = signewton.codec.encode_blocks(x, [200, 300], times=t, tag="TI-123B")
    assert enc_blk.tags == ("TI-123B",)
    assert signewton.codec.decode_group(enc_blk.payload).tags == ("TI-123B",)
    # untagged encoding is unchanged: 8-byte header, no tag
    plain = signewton.codec.encode_group(x, block_len=100, times=t)
    assert signewton.codec.decode_group(plain.payload).tags is None
    # an update keeps the tag, and appending a block updates the block count
    t_new = (T0 + np.arange(500, 600) * NS).view("datetime64[ns]")
    upd = signewton.codec.update(enc.payload, {5: x[:100]}, times={5: t_new})
    dec2 = signewton.codec.decode_group(upd.payload)
    assert dec2.tags == ("TI-123A",) and dec2.series_block_counts is not None
    assert dec2.series_block_counts.tolist() == [6]
    np.testing.assert_array_equal(ref_decode_group(upd.payload).values, dec2.values)
    # no-op update keeps the tag
    noop = signewton.codec.update(enc.payload, {}, times={})
    assert signewton.codec.decode_group(noop.payload).tags == ("TI-123A",)


def test_tagged_upsert_preserves_tag():
    start = np.datetime64("2026-09-22T00:00:00", "ns")
    sizing = signewton.codec.TimeBlockSizing(
        preferred_durations=(np.timedelta64(60, "s"),), preferred_size=60
    )
    t = start + np.arange(180, dtype=np.int64) * np.timedelta64(1, "s")
    x = np.round(np.sin(np.arange(180) * 0.1) * 10.0, 2)

    enc = signewton.codec.encode_blocks(
        x, signewton.codec.time_block_sizes(t, sizing), times=t, tag="FIC-101.PV"
    )
    assert enc.tags == ("FIC-101.PV",)
    assert enc.series_block_counts is not None
    assert enc.series_block_counts.tolist() == [3]
    for decode in (signewton.codec.decode_group, ref_decode_group):
        dec = decode(enc.payload)
        assert dec.tags == ("FIC-101.PV",)
        np.testing.assert_array_equal(dec.values, x)
        np.testing.assert_array_equal(dec.times, t)

    # upsert preserves the tag (both real update and no-op)
    t_up = start + np.array([65, 250], dtype=np.int64) * np.timedelta64(1, "s")
    x_up = np.array([42.5, 99.0])
    upd = signewton.codec.upsert(enc.payload, x_up, t_up, block_sizing=sizing)
    dec_u = signewton.codec.decode_group(upd.payload)
    assert dec_u.tags == ("FIC-101.PV",)
    assert dec_u.series_block_counts is not None
    assert dec_u.series_block_counts.tolist() == [dec_u.block_sizes.shape[0]]
    np.testing.assert_array_equal(ref_decode_group(upd.payload).values, dec_u.values)

    noop = signewton.codec.upsert(
        enc.payload,
        [],
        np.empty(0, "datetime64[ns]"),
        block_sizing=sizing,
    )
    assert signewton.codec.decode_group(noop.payload).tags == ("FIC-101.PV",)


def test_update_of_several_series_is_rejected():
    series, sizes, times = _plant(3)
    enc = signewton.codec.encode_tagged(_inputs(series, sizes, times))
    with pytest.raises(ValueError, match="several series"):
        signewton.codec.update(
            enc.payload, {0: np.zeros(3)}, times={0: np.zeros(3, "<M8[ns]")}
        )
    # Even a no-op update on multi-series must be rejected
    with pytest.raises(ValueError, match="several series"):
        signewton.codec.update(enc.payload, {}, times={})
    with pytest.raises(ValueError, match="several series"):
        signewton.codec.upsert(enc.payload, [], np.empty(0, "datetime64[ns]"))


def test_zero_block_series_between_nonempty():
    """A series with 0 blocks (block_sizes=[]) between non-empty series round-trips."""
    t_a = (T0 + np.arange(10) * NS).view("datetime64[ns]")
    t_b = np.empty(0, dtype="datetime64[ns]")
    t_c = (T0 - 500 * NS + np.arange(8) * NS).view("datetime64[ns]")
    series = {"A": np.arange(10.0), "EMPTY": np.empty(0), "C": np.arange(8.0) * 2.0}
    sizes = {"A": [4, 6], "EMPTY": [], "C": [8]}
    times = {"A": t_a, "EMPTY": t_b, "C": t_c}
    enc = signewton.codec.encode_tagged(_inputs(series, sizes, times), order="input")
    assert enc.tags == ("A", "EMPTY", "C")
    assert enc.series_block_counts is not None
    assert enc.series_block_counts.tolist() == [2, 0, 1]
    for decode in (signewton.codec.decode_group, ref_decode_group):
        dec = decode(enc.payload)
        _check(series, sizes, times, dec)
        empty = dec.series()["EMPTY"]
        assert empty.values.shape == (0,)
        assert empty.block_sizes.shape == (0,)
        assert empty.times is not None and empty.times.shape == (0,)


def test_group_time_step_with_empty_leading_blocks_at_series_boundary():
    """group_time_step (>1) works when a series starts with empty blocks."""
    # All timestamps are whole seconds in ns -> group_time_step = 10^9.
    t_a = (T0 + np.arange(0, 10) * NS).view("datetime64[ns]")
    t_b = (T0 - 3600 * NS + np.arange(0, 12) * 5 * NS).view("datetime64[ns]")
    series = {"A": np.arange(10.0), "B": np.arange(12.0)}
    sizes = {"A": [0, 5, 0, 5], "B": [0, 0, 6, 6]}
    times = {"A": t_a, "B": t_b}
    enc = signewton.codec.encode_tagged(_inputs(series, sizes, times), order="input")
    assert _format.unpack_header(enc.payload).group_time_step
    for decode in (signewton.codec.decode_group, ref_decode_group):
        dec = decode(enc.payload)
        _check(series, sizes, times, dec)


def test_lazy_series_view_mapping_semantics():
    """DecodedGroup.series() returns a lazy Mapping with full Mapping operations."""
    series, sizes, times = _plant(5, seed=7)
    enc = signewton.codec.encode_tagged(_inputs(series, sizes, times), order="input")
    dec = signewton.codec.decode_group(enc.payload)
    ref = ref_decode_group(enc.payload)

    view = dec.series()
    assert isinstance(view, Mapping)
    assert not isinstance(view, dict)
    assert len(view) == 5
    assert list(view) == list(dec.tags or ())
    assert list(view.keys()) == list(dec.tags or ())
    first_tag = list(series)[0]
    assert first_tag in view
    assert "NONEXISTENT" not in view
    assert view.get("NONEXISTENT") is None
    with pytest.raises(KeyError):
        _ = view["NONEXISTENT"]

    # Values returned are zero-copy views of the parent arrays
    part = view[first_tag]
    assert np.shares_memory(part.values, dec.values)
    assert part.times is not None and dec.times is not None
    assert np.shares_memory(part.times, dec.times)
    assert np.shares_memory(part.block_sizes, dec.block_sizes)

    # Equality works across views and dicts containing DecodedGroups with numpy arrays
    assert view == ref.series()
    assert view == dict(view.items())
    assert len(list(view.values())) == 5
    other = dict(view.items())
    del other[first_tag]
    assert view != other

    # Untagged group raises ValueError
    plain = signewton.codec.decode_group(
        signewton.codec.encode_group(np.arange(10.0), block_len=10).payload
    )
    with pytest.raises(ValueError, match="untagged"):
        plain.series()


def test_limits_num_blocks_and_num_series_rejected():
    empty_t = np.empty(0, dtype="datetime64[s]")
    # num_blocks > 65535
    with pytest.raises(ValueError, match="65535"):
        signewton.codec.encode_tagged(
            {
                "A": signewton.codec.SeriesInput(
                    np.empty(0), empty_t, np.zeros(40_000, np.int64)
                ),
                "B": signewton.codec.SeriesInput(
                    np.empty(0), empty_t, np.zeros(30_000, np.int64)
                ),
            },
        )
    # num_series > 65535
    n = 65_536
    tags = [f"T{i}" for i in range(n)]
    with pytest.raises(ValueError, match="65535"):
        _group.encode_tagged(
            tags,
            [np.empty(0, np.float64)] * n,
            [np.empty(0, np.int64)] * n,
            signewton.codec.Params(),
            None,
            0,
            "input",
        )
    # 0 series
    with pytest.raises(ValueError, match="1 to 65535"):
        signewton.codec.encode_tagged({})


@pytest.mark.parametrize(
    "tags,msg",
    [
        (["a", "a"], "twice"),
        ([""], "1 to 255"),
        (["x" * 256], "1 to 255"),
        (["a\0b"], "NUL"),
    ],
)
def test_bad_tags_are_rejected(tags, msg):
    if len(set(tags)) < len(tags):
        # a Mapping can't hold duplicates: go through the binding directly
        with pytest.raises(ValueError, match=msg):
            _group.encode_tagged(
                tags,
                [np.zeros(2)] * 2,
                [np.array([2])] * 2,
                signewton.codec.Params(),
                None,
                0,
                "input",
            )
        return
    t2 = np.array([0, 1], dtype="datetime64[s]")
    with pytest.raises(ValueError, match=msg):
        signewton.codec.encode_tagged(
            {tags[0]: signewton.codec.SeriesInput(np.zeros(2), t2, [2])}
        )


def _rebuild(payload: bytes, edit) -> bytes:
    """Decompresses a tagged group's body, edits it, and recompresses it."""
    header = payload[:10]
    body = bytearray(zstandard.ZstdDecompressor().decompress(payload[10:]))
    edit(body)
    return header + zstandard.ZstdCompressor().compress(bytes(body))


def test_corrupt_series_tables_are_rejected():
    t10 = np.arange(10, dtype=np.int64).view("datetime64[s]")
    t5 = np.arange(5, dtype=np.int64).view("datetime64[s]")
    enc = signewton.codec.encode_tagged(
        {
            "A": signewton.codec.SeriesInput(np.arange(10.0), t10, [10]),
            "B": signewton.codec.SeriesInput(np.arange(5.0), t5, [5]),
        },
        order="input",
    )
    assert _format.unpack_header(enc.payload).num_series == 2

    def counts(body):
        body[0] = 2  # series A claims 2 blocks: counts add up to 3

    def bad_layout_pad(body):
        body[4] |= 0x04  # bit 2 is padding for 2 series

    def dup(body):
        body[5 + 2] = ord("A")  # "A\0B\0" -> "A\0A\0"

    def empty_tag(body):
        body[5] = 0  # "\0\0B\0" -> empty first tag

    def bad_utf8(body):
        body[5] = 0xFF  # invalid UTF-8 byte in first tag

    def unterminated(body):
        del body[5:]
        body.extend(b"A" * 300)

    for edit, msg in [
        (counts, "add up"),
        (bad_layout_pad, "padding"),
        (dup, "twice|unique"),
        (empty_tag, "1 to 255|empty"),
        (bad_utf8, "UTF-8"),
        (unterminated, "tag"),
    ]:
        bad = _rebuild(enc.payload, edit)
        for decode in (signewton.codec.decode_group, ref_decode_group):
            with pytest.raises(ValueError, match=msg):
                decode(bad)

    # Tagged group header must not set GROUP_FLAG_BYTE_PLANES (bit 0)
    bad_flags = bytearray(enc.payload)
    bad_flags[1] |= _format.GROUP_FLAG_BYTE_PLANES
    with pytest.raises(ValueError, match="byte_planes"):
        _format.unpack_header(bytes(bad_flags))
    for decode in (signewton.codec.decode_group, ref_decode_group):
        with pytest.raises(ValueError, match="byte_planes"):
            decode(bytes(bad_flags))

    # num_series == 0 with bit 5 set
    no_series = bytearray(enc.payload)
    no_series[8:10] = b"\0\0"
    for decode in (signewton.codec.decode_group, ref_decode_group):
        with pytest.raises(ValueError, match="no series"):
            decode(bytes(no_series))

    # Truncated 9-byte header with bit 5 set
    short_hdr = enc.payload[:9]
    for decode in (signewton.codec.decode_group, ref_decode_group):
        with pytest.raises(ValueError, match="10-byte header"):
            decode(short_hdr)


def test_time_chain_restarts_per_series():
    # Series B starts before series A ends; within each series times are monotonic.
    a = (T0 + np.arange(0, 1000, 10) * NS).view("datetime64[ns]")
    b = (T0 - 3600 * NS + np.arange(0, 1000, 7) * NS).view("datetime64[ns]")
    series = {"A": np.ones(a.shape[0]), "B": np.zeros(b.shape[0])}
    times = {"A": a, "B": b}
    sizes = {"A": [50, 0, 50], "B": [b.shape[0]]}
    enc = signewton.codec.encode_tagged(_inputs(series, sizes, times), order="input")
    for decode in (signewton.codec.decode_group, ref_decode_group):
        _check(series, sizes, times, decode(enc.payload))


@pytest.mark.parametrize("order", ["shape", "tag", "input"])
def test_multi_series_escaped_values_match_separate_encode(order):
    """Regression: escaped values across >=2 series must be byte-planed together across
    the whole group, not per-series sub-slices."""
    rng = np.random.default_rng(7)
    s1 = np.round(20.0 + 0.1 * rng.normal(size=200), 2)
    s1[5] = np.inf
    s1[6] = np.inf  # repeat escape
    s1[40] = -9999.0  # finite sentinel outlier
    s1[120] = -np.inf

    s2 = np.round(100.0 + 0.5 * rng.normal(size=180), 1)
    s2[0] = -np.inf
    s2[15] = 1e9
    s2[16] = 1e9  # repeat escape
    s2[99] = np.nan
    s2[150] = np.inf

    s3 = np.round(5.0 + 0.01 * rng.normal(size=160), 3)
    s3[10] = -1e12
    s3[80] = np.inf

    series = {"U1.TI-101": s1, "U1.PIC-202": s2, "U2.FI-303": s3}
    sizes = {"U1.TI-101": [100, 100], "U1.PIC-202": [90, 90], "U2.FI-303": [160]}
    times = {
        tag: (T0 + np.arange(arr.shape[0]) * NS).view("datetime64[ns]")
        for tag, arr in series.items()
    }
    params = signewton.codec.Params(noise_floor_sigma=0.0)
    enc = signewton.codec.encode_tagged(
        _inputs(series, sizes, times), params, order=order
    )
    for decode in (signewton.codec.decode_group, ref_decode_group):
        dec = decode(enc.payload)
        split = dec.series()
        for tag, part in split.items():
            alone = signewton.codec.decode_group(
                signewton.codec.encode_blocks(
                    series[tag], sizes[tag], params, times=times[tag]
                ).payload
            )
            np.testing.assert_array_equal(part.values, alone.values)
        # Explicitly verify exact non-finite / sentinel values survive across all 3 series
        assert split["U1.TI-101"].values[5] == np.inf
        assert split["U1.TI-101"].values[6] == np.inf
        assert split["U1.TI-101"].values[40] == -9999.0
        assert split["U1.TI-101"].values[120] == -np.inf
        assert split["U1.PIC-202"].values[0] == -np.inf
        assert split["U1.PIC-202"].values[15] == 1e9
        assert split["U1.PIC-202"].values[16] == 1e9
        assert np.isnan(split["U1.PIC-202"].values[99])
        assert split["U1.PIC-202"].values[150] == np.inf
        assert split["U2.FI-303"].values[80] == np.inf


def test_verify_tagged_single_and_multi_series():
    """signewton.codec.verify supports tag= on single-series APIs, encode_tagged, and
    fixed_point on both 1-series and multi-series tagged groups."""
    x = np.round(np.random.default_rng(11).normal(20, 1, 500), 2)
    t = (T0 + np.arange(500) * NS).view("datetime64[ns]")
    params = signewton.codec.Params()

    eg = signewton.codec.encode_group(x, params, block_len=100, times=t, tag="TI-101")
    assert (
        verify.encode_group(eg, x, params, block_len=100, times=t, tag="TI-101") == []
    )
    assert verify.encode_group(eg, x, params, block_len=100, times=t, tag="WRONG")
    assert verify.fixed_point(eg.payload, params) == []

    eb = signewton.codec.encode_blocks(x, [200, 300], params, times=t, tag="TI-102")
    assert verify.encode_blocks(eb, x, [200, 300], params, times=t, tag="TI-102") == []
    assert verify.fixed_point(eb.payload, params) == []

    # Multi-series with overlapping timestamps across series.
    series, sizes, times = _plant(num_series=8, seed=3)
    inputs = _inputs(series, sizes, times)
    for order in ("shape", "tag", "input"):
        enc = signewton.codec.encode_tagged(inputs, params, order=order)
        assert verify.encode_tagged(enc, inputs, params, order=order) == []
        assert verify.fixed_point(enc.payload, params) == []


def test_time_block_sizing_heterogeneous_and_burst_subdivision():
    """TimeBlockSizing picks epoch-aligned durations by log-ratio distance and
    subdivides bursts by powers of 2."""
    # 1 Hz for 1 hour -> 3600 samples. 15m = 900 (ratio 0.9), 5m = 300 (ratio 0.3), 1h = 3600 (ratio 3.6) -> picks 15m (4 blocks of 900)
    t_1hz = np.datetime64("2026-01-01T00:00:00", "s") + np.arange(
        3600, dtype=np.int64
    ).astype("timedelta64[s]")
    sizes_1hz = signewton.codec.time_block_sizes(t_1hz)
    assert sizes_1hz.tolist() == [900, 900, 900, 900]

    # 100 Hz for 30s -> 3000 samples. 5s = 500 (ratio 0.5), 15s = 1500 (ratio 1.5) -> 15s (log(1.5) < log(2.0))!
    t_100hz = np.datetime64("2026-01-01T00:00:00", "ms") + (
        np.arange(3000, dtype=np.int64) * 10
    ).astype("timedelta64[ms]")
    sizes_100hz = signewton.codec.time_block_sizes(t_100hz)
    assert sizes_100hz.tolist() == [1500, 1500]

    # Burst exceeding max_block_len even at smallest preferred duration -> power-of-2 time subdivision!
    # 200 samples in 1 second (5ms apart), smallest preferred duration 1s, max_block_len=60:
    # 1000ms -> 200 (>60); 500ms -> 100 (>60); 250ms -> 50 (<=60) -> 4 blocks of 50!
    t_burst = np.datetime64("2026-01-01T00:00:00", "ms") + (
        np.arange(200, dtype=np.int64) * 5
    ).astype("timedelta64[ms]")
    sizing = signewton.codec.TimeBlockSizing(
        preferred_size=40,
        preferred_durations=(np.timedelta64(1, "s"),),
        max_block_len=60,
    )
    assert signewton.codec.time_block_sizes(t_burst, sizing).tolist() == [
        50,
        50,
        50,
        50,
    ]

    # Degenerate equal-timestamp burst > max_block_len -> chunk fallback
    t_dup = np.full(130, np.datetime64("2026-01-01T00:00:00", "ms"))
    assert signewton.codec.time_block_sizes(t_dup, sizing).tolist() == [60, 60, 10]

    # encode_tagged with default TimeBlockSizing() (no block_sizes needed!)
    enc = signewton.codec.encode_tagged(
        {
            "SLOW": signewton.codec.SeriesInput(np.sin(np.arange(3600) * 0.01), t_1hz),
            "EMPTY": signewton.codec.SeriesInput(
                np.empty(0), np.empty(0, dtype="datetime64[s]")
            ),
        },
        order="input",
    )
    dec = signewton.codec.decode_group(enc.payload).series()
    assert dec["SLOW"].block_sizes.tolist() == [900, 900, 900, 900]
    assert dec["EMPTY"].block_sizes.tolist() == []


def test_upsert_end_time_guard():
    start = np.datetime64("2026-01-01T00:00:00", "s")
    end = np.datetime64("2026-01-01T00:02:00", "s")
    t_ok = start + np.array([0, 59, 119], dtype="timedelta64[s]")
    enc = signewton.codec.encode_group([1.0, 2.0, 3.0], block_len=10, times=t_ok)
    assert signewton.codec.decode_group(enc.payload).values.size == 3
    with pytest.raises(ValueError, match="end_time"):
        signewton.codec.upsert(enc.payload, [4.0], [end], end_time=end)


def test_mixed_series_layouts_all_efforts_and_ops():
    """Heterogeneous tagged groups choose mixed per-series layouts at efforts 1–2 and 5–9,
    match the pure-Python reference decoder, and survive split_tagged and concat."""
    rng = np.random.default_rng(77)
    n = 4096
    # Narrow-residual decimal ramp -> strongly prefers byte planes.
    narrow = np.round(20.0 + 0.01 * np.sin(np.linspace(0.0, 8.0, n)), 2)
    # Wide-residual unfloored random walk -> strongly prefers bit planes.
    wide = np.cumsum(rng.normal(0.0, 1.0, n))
    # Constant all-zero-residual series -> takes byte planes via all-zero shortcut.
    const = np.full(n, 42.5)
    # Short series (< TRIAL_MIN_PLANE_BYTES * 8 = 512 samples) -> takes heuristic fallback.
    short_wide = np.cumsum(rng.normal(0.0, 1.0, 120))
    # Empty series (0 blocks).
    empty = np.empty(0, dtype=np.float64)

    series = {
        "NARROW": narrow,
        "WIDE": wide,
        "CONST": const,
        "SHORT_WIDE": short_wide,
        "EMPTY": empty,
    }
    sizes = {
        "NARROW": [1024, 1024, 1024, 1024],
        "WIDE": [1024, 1024, 1024, 1024],
        "CONST": [1024, 1024, 1024, 1024],
        "SHORT_WIDE": [120],
        "EMPTY": [],
    }
    times = {
        tag: (T0 + np.arange(arr.shape[0]) * NS).view("datetime64[ns]")
        for tag, arr in series.items()
    }
    params = signewton.codec.Params(noise_floor_sigma=0.0)
    inputs = _inputs(series, sizes, times)

    alone = {
        tag: signewton.codec.decode_group(
            signewton.codec.encode_blocks(
                arr, sizes[tag], params, times=times[tag]
            ).payload
        )
        for tag, arr in series.items()
    }

    for effort in range(1, 10):
        enc = signewton.codec.encode_tagged(
            inputs, params, effort=effort, order="input"
        )
        # Header bit 0 must be 0 on tagged groups.
        assert not _format.unpack_header(enc.payload).byte_planes
        # Both Rust and pure-Python reference decoders must agree and match solo encodes.
        dec_rs = signewton.codec.decode_group(enc.payload)
        dec_py = ref_decode_group(enc.payload)
        np.testing.assert_array_equal(dec_rs.values, dec_py.values)
        assert dec_rs.times is not None and dec_py.times is not None
        np.testing.assert_array_equal(dec_rs.times, dec_py.times)
        assert dec_rs.tags == dec_py.tags
        for tag, part in dec_rs.series().items():
            np.testing.assert_array_equal(part.values, alone[tag].values)
            if part.times is not None:
                np.testing.assert_array_equal(part.times, alone[tag].times)

        # Inspect series_layouts bitmask in the decompressed series table.
        body = zstandard.ZstdDecompressor().decompress(enc.payload[10:])
        layout_byte = body[2 * len(series)]
        layouts = [bool((layout_byte >> s) & 1) for s in range(len(series))]
        if effort in (1, 2, 5, 6, 7, 8):
            assert any(layouts) and not all(layouts), (
                f"effort={effort} expected mixed layouts, got {layouts}"
            )
        elif effort in (3, 4):
            # Efforts 3–4 use uniform layout across all series.
            assert all(layouts) or not any(layouts), (
                f"effort={effort} expected uniform layout, got {layouts}"
            )
        # Effort 9 tries both mixed and uniform and keeps the smaller frame.

    # Lossless split_tagged (both keep_tag=False and keep_tag=True) on a mixed-plane group.
    mixed = signewton.codec.encode_tagged(inputs, params, effort=5, order="input")
    for keep_tag in (False, True):
        parts = signewton.codec.split_tagged(mixed.payload, keep_tag=keep_tag, effort=5)
        assert set(parts) == set(series)
        for tag, blob in parts.items():
            d_rs = signewton.codec.decode_group(blob)
            d_py = ref_decode_group(blob)
            np.testing.assert_array_equal(d_rs.values, alone[tag].values)
            np.testing.assert_array_equal(d_py.values, alone[tag].values)
            if keep_tag:
                assert d_rs.tags == (tag,)
            else:
                assert d_rs.tags is None
        # Concatenating consecutive non-overlapping chunks split from mixed groups works cleanly.
        later_times = {
            tag: (T0 + (n + np.arange(arr.shape[0])) * NS).view("datetime64[ns]")
            for tag, arr in series.items()
        }
        mixed_later = signewton.codec.encode_tagged(
            _inputs(series, sizes, later_times), params, effort=5, order="input"
        )
        parts_later = signewton.codec.split_tagged(
            mixed_later.payload, keep_tag=keep_tag, effort=5
        )
        wide_twice = signewton.codec.concat(
            [parts["WIDE"], parts_later["WIDE"]], effort=5
        )
        d_cat = signewton.codec.decode_group(wide_twice)
        np.testing.assert_array_equal(
            d_cat.values, np.concatenate([alone["WIDE"].values, alone["WIDE"].values])
        )


def test_small_tagged_groups_effort9_never_larger_than_4_or_5():
    """Small heterogeneous and near-identical tagged groups keep short planes unflushed
    at effort 5, and effort 9 is never larger than effort 4 or effort 5."""
    rng = np.random.default_rng(2026)
    params = signewton.codec.Params(noise_floor_sigma=0.0)
    for seed in range(12):
        n = int(rng.integers(16, 120))
        t = (T0 + np.arange(n) * NS).view("datetime64[ns]")
        if seed % 2 == 0:
            # Near-identical smooth series (worst case if entropy flush isn't gated).
            base = np.round(10.0 + 0.05 * np.sin(np.linspace(0.0, 3.0, n)), 2)
            series = {f"S{i}": base + (0.01 * i if i % 2 else 0.0) for i in range(6)}
        else:
            # Small heterogeneous mix of smooth, noisy, and constant series.
            series = {
                "SMOOTH": np.round(20.0 + 0.01 * np.arange(n), 2),
                "WALK": np.cumsum(rng.normal(0.0, 1.0, n)),
                "NOISE": rng.normal(0.0, 50.0, n),
                "CONST": np.full(n, 3.14),
            }
        inputs = {
            tag: signewton.codec.SeriesInput(vals, t, [n])
            for tag, vals in series.items()
        }
        e4 = signewton.codec.encode_tagged(inputs, params, effort=4).payload
        e5 = signewton.codec.encode_tagged(inputs, params, effort=5).payload
        e9 = signewton.codec.encode_tagged(inputs, params, effort=9).payload
        assert len(e9) <= len(e4), f"seed={seed}: e9={len(e9)} > e4={len(e4)}"
        assert len(e9) <= len(e5), f"seed={seed}: e9={len(e9)} > e5={len(e5)}"
        # All three decode identically in both decoders.
        ref = signewton.codec.decode_group(e4).values
        for blob in (e5, e9):
            np.testing.assert_array_equal(
                signewton.codec.decode_group(blob).values, ref
            )
            np.testing.assert_array_equal(ref_decode_group(blob).values, ref)
