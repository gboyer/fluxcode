# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Garry Boyer
"""Tagged (multi-series) block groups: round trips, lazy views, time blocks, validation."""

from collections.abc import Mapping

import numpy as np
import pytest
import zstandard

import fluxcode
from fluxcode import _format, _group, verify
from fluxcode._reference_decoder import decode_group as ref_decode_group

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


def _check(series, sizes, times, decoded):
    """Each series decodes exactly as it does encoded alone (blocks are independent)."""
    split = decoded.series()
    assert set(split) == set(series)
    for tag, part in split.items():
        alone = fluxcode.decode_group(
            fluxcode.encode_blocks(
                series[tag], sizes[tag], times=None if times is None else times[tag]
            ).payload
        )
        assert part.block_sizes.tolist() == list(sizes[tag])
        np.testing.assert_array_equal(part.values, alone.values)
        if times is not None:
            np.testing.assert_array_equal(part.times, times[tag])


@pytest.mark.parametrize("order", ["shape", "tag", "input"])
@pytest.mark.parametrize("timed", [True, False])
def test_round_trip_rust_and_reference(order, timed):
    series, sizes, times = _plant()
    enc = fluxcode.encode_tagged(
        series, block_sizes=sizes, times=times if timed else None, order=order
    )
    if order == "input":
        assert enc.tags == tuple(series)
    assert enc.tags is not None and enc.series_block_counts is not None
    if order == "tag":
        assert list(enc.tags) == sorted(series, key=str.encode)
    for decode in (fluxcode.decode_group, ref_decode_group):
        dec = decode(enc.payload)
        assert dec.tags == enc.tags and dec.series_block_counts is not None
        assert dec.series_block_counts.tolist() == enc.series_block_counts.tolist()
        _check(series, sizes, times if timed else None, dec)
    rust, ref = fluxcode.decode_group(enc.payload), ref_decode_group(enc.payload)
    np.testing.assert_array_equal(rust.values, ref.values)
    if timed:
        np.testing.assert_array_equal(rust.times, ref.times)


def test_single_tagged_series_keeps_its_tag_and_updates():
    x = np.round(np.random.default_rng(1).normal(20, 1, 500), 1)
    t = (T0 + np.arange(500) * NS).view("datetime64[ns]")
    enc = fluxcode.encode_group(x, block_len=100, times=t, tag="TI-123A")
    assert enc.tags == ("TI-123A",)
    dec = fluxcode.decode_group(enc.payload)
    assert dec.tags == ("TI-123A",) and ref_decode_group(enc.payload).tags == dec.tags
    np.testing.assert_array_equal(dec.values, x)
    # encode_blocks with tag= also produces a 1-series tagged group
    enc_blk = fluxcode.encode_blocks(x, [200, 300], times=t, tag="TI-123B")
    assert enc_blk.tags == ("TI-123B",)
    assert fluxcode.decode_group(enc_blk.payload).tags == ("TI-123B",)
    # untagged encoding is unchanged: 8-byte header, no tag
    plain = fluxcode.encode_group(x, block_len=100, times=t)
    assert fluxcode.decode_group(plain.payload).tags is None
    # an update keeps the tag, and appending a block updates the block count
    t_new = (T0 + np.arange(500, 600) * NS).view("datetime64[ns]")
    upd = fluxcode.update(enc.payload, {5: x[:100]}, times={5: t_new})
    dec2 = fluxcode.decode_group(upd.payload)
    assert dec2.tags == ("TI-123A",) and dec2.series_block_counts is not None
    assert dec2.series_block_counts.tolist() == [6]
    np.testing.assert_array_equal(ref_decode_group(upd.payload).values, dec2.values)
    # no-op update keeps the tag
    noop = fluxcode.update(enc.payload, {}, times={})
    assert fluxcode.decode_group(noop.payload).tags == ("TI-123A",)


def test_time_blocks_with_tag_and_updates():
    start = np.datetime64("2026-09-22T00:00:00", "ns")
    dur = np.timedelta64(60, "s")
    t = start + np.arange(180, dtype=np.int64) * np.timedelta64(1, "s")
    x = np.round(np.sin(np.arange(180) * 0.1) * 10.0, 2)

    enc = fluxcode.encode_time_blocks(
        x, t, start_time=start, block_duration=dur, tag="FIC-101.PV"
    )
    assert enc.tags == ("FIC-101.PV",)
    assert enc.series_block_counts is not None
    assert enc.series_block_counts.tolist() == [3]
    for decode in (fluxcode.decode_group, ref_decode_group):
        dec = decode(enc.payload)
        assert dec.tags == ("FIC-101.PV",)
        np.testing.assert_array_equal(dec.values, x)
        np.testing.assert_array_equal(dec.times, t)

    # update_time_blocks preserves the tag (both real update and no-op)
    t_up = start + np.array([65, 250], dtype=np.int64) * np.timedelta64(1, "s")
    x_up = np.array([42.5, 99.0])
    upd = fluxcode.update_time_blocks(
        enc.payload, x_up, t_up, start_time=start, block_duration=dur
    )
    dec_u = fluxcode.decode_group(upd.payload)
    assert dec_u.tags == ("FIC-101.PV",)
    assert dec_u.series_block_counts is not None
    assert dec_u.series_block_counts.tolist() == [5]
    np.testing.assert_array_equal(ref_decode_group(upd.payload).values, dec_u.values)

    noop = fluxcode.update_time_blocks(
        enc.payload,
        [],
        np.empty(0, "datetime64[ns]"),
        start_time=start,
        block_duration=dur,
    )
    assert fluxcode.decode_group(noop.payload).tags == ("FIC-101.PV",)

    # replace_time_blocks preserves the tag
    t_rep = start + np.arange(60, 120, dtype=np.int64) * np.timedelta64(1, "s")
    x_rep = np.full(60, 7.25)
    rep = fluxcode.replace_time_blocks(
        enc.payload, [1], x_rep, t_rep, start_time=start, block_duration=dur
    )
    dec_r = fluxcode.decode_group(rep.payload)
    assert dec_r.tags == ("FIC-101.PV",)
    assert dec_r.series_block_counts is not None
    assert dec_r.series_block_counts.tolist() == [3]
    np.testing.assert_array_equal(dec_r.values[60:120], x_rep)
    np.testing.assert_array_equal(ref_decode_group(rep.payload).values, dec_r.values)


def test_update_of_several_series_is_rejected():
    start = np.datetime64(T0, "ns")
    dur = np.timedelta64(60, "s")
    series, sizes, times = _plant(3)
    enc = fluxcode.encode_tagged(series, block_sizes=sizes, times=times)
    with pytest.raises(ValueError, match="several series"):
        fluxcode.update(
            enc.payload, {0: np.zeros(3)}, times={0: np.zeros(3, "<M8[ns]")}
        )
    # Even a no-op update on multi-series must be rejected
    with pytest.raises(ValueError, match="several series"):
        fluxcode.update(enc.payload, {}, times={})
    with pytest.raises(ValueError, match="several series"):
        fluxcode.update_time_blocks(
            enc.payload,
            [],
            np.empty(0, "datetime64[ns]"),
            start_time=start,
            block_duration=dur,
        )
    with pytest.raises(ValueError, match="several series"):
        fluxcode.replace_time_blocks(
            enc.payload,
            [],
            [],
            np.empty(0, "datetime64[ns]"),
            start_time=start,
            block_duration=dur,
        )


@pytest.mark.parametrize("timed", [True, False])
def test_zero_block_series_between_nonempty(timed):
    """A series with 0 blocks (block_sizes=[]) between non-empty series round-trips."""
    t_a = (T0 + np.arange(10) * NS).view("datetime64[ns]")
    t_b = np.empty(0, dtype="datetime64[ns]")
    t_c = (T0 - 500 * NS + np.arange(8) * NS).view("datetime64[ns]")
    series = {"A": np.arange(10.0), "EMPTY": np.empty(0), "C": np.arange(8.0) * 2.0}
    sizes = {"A": [4, 6], "EMPTY": [], "C": [8]}
    times = {"A": t_a, "EMPTY": t_b, "C": t_c} if timed else None
    enc = fluxcode.encode_tagged(series, block_sizes=sizes, times=times, order="input")
    assert enc.tags == ("A", "EMPTY", "C")
    assert enc.series_block_counts is not None
    assert enc.series_block_counts.tolist() == [2, 0, 1]
    for decode in (fluxcode.decode_group, ref_decode_group):
        dec = decode(enc.payload)
        _check(series, sizes, times, dec)
        empty = dec.series()["EMPTY"]
        assert empty.values.shape == (0,)
        assert empty.block_sizes.shape == (0,)
        if timed:
            assert empty.times is not None and empty.times.shape == (0,)
        else:
            assert empty.times is None


def test_group_time_step_with_empty_leading_blocks_at_series_boundary():
    """group_time_step (>1) works when a series starts with empty blocks."""
    # All timestamps are whole seconds in ns -> group_time_step = 10^9.
    t_a = (T0 + np.arange(0, 10) * NS).view("datetime64[ns]")
    t_b = (T0 - 3600 * NS + np.arange(0, 12) * 5 * NS).view("datetime64[ns]")
    series = {"A": np.arange(10.0), "B": np.arange(12.0)}
    sizes = {"A": [0, 5, 0, 5], "B": [0, 0, 6, 6]}
    times = {"A": t_a, "B": t_b}
    enc = fluxcode.encode_tagged(series, block_sizes=sizes, times=times, order="input")
    assert _format.unpack_header(enc.payload).group_time_step
    for decode in (fluxcode.decode_group, ref_decode_group):
        dec = decode(enc.payload)
        _check(series, sizes, times, dec)


def test_lazy_series_view_mapping_semantics():
    """DecodedGroup.series() returns a lazy Mapping with full Mapping operations."""
    series, sizes, times = _plant(5, seed=7)
    enc = fluxcode.encode_tagged(series, block_sizes=sizes, times=times, order="input")
    dec = fluxcode.decode_group(enc.payload)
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
    plain = fluxcode.decode_group(
        fluxcode.encode_group(np.arange(10.0), block_len=10).payload
    )
    with pytest.raises(ValueError, match="untagged"):
        plain.series()


def test_limits_num_blocks_and_num_series_rejected():
    # num_blocks > 65535
    with pytest.raises(ValueError, match="65535"):
        fluxcode.encode_tagged(
            {"A": np.empty(0), "B": np.empty(0)},
            block_sizes={
                "A": np.zeros(40_000, np.int64),
                "B": np.zeros(30_000, np.int64),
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
            fluxcode.Params(),
            None,
            0,
            "input",
        )
    # 0 series
    with pytest.raises(ValueError, match="1 to 65535"):
        fluxcode.encode_tagged({}, block_sizes={})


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
                fluxcode.Params(),
                None,
                0,
                "input",
            )
        return
    with pytest.raises(ValueError, match=msg):
        fluxcode.encode_tagged({tags[0]: np.zeros(2)}, block_sizes={tags[0]: [2]})


def _rebuild(payload: bytes, edit) -> bytes:
    """Decompresses a tagged group's body, edits it, and recompresses it."""
    header = payload[:10]
    body = bytearray(zstandard.ZstdDecompressor().decompress(payload[10:]))
    edit(body)
    return header + zstandard.ZstdCompressor().compress(bytes(body))


def test_corrupt_series_tables_are_rejected():
    series = {"A": np.arange(10.0), "B": np.arange(5.0)}
    enc = fluxcode.encode_tagged(
        series, block_sizes={"A": [10], "B": [5]}, order="input"
    )
    assert _format.unpack_header(enc.payload).num_series == 2

    def counts(body):
        body[0] = 2  # series A claims 2 blocks: counts add up to 3

    def dup(body):
        body[4 + 2] = ord("A")  # "A\0B\0" -> "A\0A\0"

    def empty_tag(body):
        body[4] = 0  # "\0\0B\0" -> empty first tag

    def bad_utf8(body):
        body[4] = 0xFF  # invalid UTF-8 byte in first tag

    def unterminated(body):
        del body[4:]
        body.extend(b"A" * 300)

    for edit, msg in [
        (counts, "add up"),
        (dup, "twice|unique"),
        (empty_tag, "1 to 255|empty"),
        (bad_utf8, "UTF-8"),
        (unterminated, "tag"),
    ]:
        bad = _rebuild(enc.payload, edit)
        for decode in (fluxcode.decode_group, ref_decode_group):
            with pytest.raises(ValueError, match=msg):
                decode(bad)

    # num_series == 0 with bit 5 set
    no_series = bytearray(enc.payload)
    no_series[8:10] = b"\0\0"
    for decode in (fluxcode.decode_group, ref_decode_group):
        with pytest.raises(ValueError, match="no series"):
            decode(bytes(no_series))

    # Truncated 9-byte header with bit 5 set
    short_hdr = enc.payload[:9]
    for decode in (fluxcode.decode_group, ref_decode_group):
        with pytest.raises(ValueError, match="10-byte header"):
            decode(short_hdr)


def test_time_chain_restarts_per_series():
    # Series B starts before series A ends; within each series times are monotonic.
    a = (T0 + np.arange(0, 1000, 10) * NS).view("datetime64[ns]")
    b = (T0 - 3600 * NS + np.arange(0, 1000, 7) * NS).view("datetime64[ns]")
    series = {"A": np.ones(a.shape[0]), "B": np.zeros(b.shape[0])}
    times = {"A": a, "B": b}
    sizes = {"A": [50, 0, 50], "B": [b.shape[0]]}
    enc = fluxcode.encode_tagged(series, block_sizes=sizes, times=times, order="input")
    for decode in (fluxcode.decode_group, ref_decode_group):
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
    params = fluxcode.Params(noise_floor_sigma=0.0)
    enc = fluxcode.encode_tagged(series, params, block_sizes=sizes, order=order)
    for decode in (fluxcode.decode_group, ref_decode_group):
        dec = decode(enc.payload)
        split = dec.series()
        for tag, part in split.items():
            alone = fluxcode.decode_group(
                fluxcode.encode_blocks(series[tag], sizes[tag], params).payload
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
    """fluxcode.verify supports tag= on single-series APIs, encode_tagged, and
    fixed_point on both 1-series and multi-series tagged groups."""
    x = np.round(np.random.default_rng(11).normal(20, 1, 500), 2)
    t = (T0 + np.arange(500) * NS).view("datetime64[ns]")
    params = fluxcode.Params()

    eg = fluxcode.encode_group(x, params, block_len=100, times=t, tag="TI-101")
    assert (
        verify.encode_group(eg, x, params, block_len=100, times=t, tag="TI-101") == []
    )
    assert verify.encode_group(eg, x, params, block_len=100, times=t, tag="WRONG")
    assert verify.fixed_point(eg.payload, params) == []

    eb = fluxcode.encode_blocks(x, [200, 300], params, times=t, tag="TI-102")
    assert verify.encode_blocks(eb, x, [200, 300], params, times=t, tag="TI-102") == []
    assert verify.fixed_point(eb.payload, params) == []

    start = np.datetime64("2026-09-22T00:00:00", "ns")
    dur = np.timedelta64(60, "s")
    t_tb = start + np.arange(180, dtype=np.int64) * np.timedelta64(1, "s")
    x_tb = np.round(np.sin(np.arange(180) * 0.1) * 10.0, 2)
    etb = fluxcode.encode_time_blocks(
        x_tb, t_tb, params, start_time=start, block_duration=dur, tag="FIC-101"
    )
    assert (
        verify.encode_time_blocks(
            etb, x_tb, t_tb, params, start_time=start, block_duration=dur, tag="FIC-101"
        )
        == []
    )
    assert verify.fixed_point(etb.payload, params) == []

    # Multi-series with overlapping timestamps across series.
    series, sizes, times = _plant(num_series=8, seed=3)
    for order in ("shape", "tag", "input"):
        enc = fluxcode.encode_tagged(
            series, params, block_sizes=sizes, times=times, order=order
        )
        assert (
            verify.encode_tagged(
                enc, series, params, block_sizes=sizes, times=times, order=order
            )
            == []
        )
        assert verify.fixed_point(enc.payload, params) == []
    # Untimed multi-series as well.
    enc_u = fluxcode.encode_tagged(series, params, block_sizes=sizes, order="shape")
    assert (
        verify.encode_tagged(enc_u, series, params, block_sizes=sizes, order="shape")
        == []
    )
    assert verify.fixed_point(enc_u.payload, params) == []
