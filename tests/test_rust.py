# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Garry Boyer
"""Tests for the Rust production backend (``fluxcode_rs``): interface version, policy
constants, SIMD backend, thread safety, low-level argument validation, corrupt-frame
handling, and bit-for-bit parity with the pure-Python reference decoder.
"""

import platform
from concurrent.futures import ThreadPoolExecutor

import fluxcode_rs
import numpy as np
import pytest
import zstandard

import fluxcode
from fluxcode import Params, _compress, _format, _reference_decoder, verify
from fluxcode._reference_decoder import decode_group as ref_decode_group
from fluxcode._types import MAX_EFFORT, MIN_EFFORT
from tests._signals import KINDS, discrete_minute, minute


def _timed_inputs():
    rng = np.random.default_rng(5)
    x = minute("noisy-sine", 1)[:6000]
    regular = np.datetime64("2026-01-01") + np.arange(6000) * np.timedelta64(10, "ms")
    irregular = np.datetime64("2026-01-01") + np.cumsum(
        rng.integers(1, 40, 6000)
    ).astype("timedelta64[ms]")
    yield x, regular
    yield x, irregular


def _assert_matches_reference(payload: bytes, ctx: str = "") -> None:
    rust_dec = fluxcode.decode_group(payload)
    ref_dec = ref_decode_group(payload)
    np.testing.assert_array_equal(
        np.isnan(rust_dec.values), np.isnan(ref_dec.values), err_msg=ctx
    )
    finite = ~np.isnan(rust_dec.values)
    np.testing.assert_array_equal(
        rust_dec.values[finite].view(np.uint64),
        ref_dec.values[finite].view(np.uint64),
        err_msg=ctx,
    )
    np.testing.assert_array_equal(
        rust_dec.block_sizes, ref_dec.block_sizes, err_msg=ctx
    )
    if ref_dec.times is None:
        assert rust_dec.times is None, ctx
    else:
        assert rust_dec.times is not None, ctx
        assert rust_dec.times.dtype == ref_dec.times.dtype, ctx
        np.testing.assert_array_equal(rust_dec.times, ref_dec.times, err_msg=ctx)


def test_interface_version_matches():
    assert _compress._rust is fluxcode_rs
    assert fluxcode_rs.INTERFACE_VERSION == _compress.RUST_INTERFACE_VERSION


def test_policy_constants_match():
    """The Rust copies of the encoder's policy constants match ``fluxcode/_compress.py``."""
    assert fluxcode_rs.FLUSH_MIN_DENSITY == _compress.FLUSH_MIN_DENSITY
    assert fluxcode_rs.FLUSH_MIN_PLANE_BYTES == _compress.FLUSH_MIN_PLANE_BYTES
    assert fluxcode_rs.SERIES_FLUSH_MIN_BYTES == _compress.SERIES_FLUSH_MIN_BYTES
    assert fluxcode_rs.BYTE_PLANES_BIT == _compress.BYTE_PLANES_BIT
    assert fluxcode_rs.BYTE_PLANES_MAX_SHARE == _compress.BYTE_PLANES_MAX_SHARE


def test_format_constants_match_reference_decoder():
    """Wire-format constants in ``fluxcode._reference_decoder`` agree with ``_format``."""
    ref = _reference_decoder
    assert ref._FORMAT_VERSION == _format.FORMAT_VERSION
    assert ref._HEADER.size == _format.HEADER_BYTES
    assert ref._MAX_GROUP_SAMPLES == _format.MAX_GROUP_SAMPLES
    assert ref._MAX_BLOCK_LEN == _format.MAX_BLOCK_LEN
    assert ref._MAX_TAG_BYTES == _format.MAX_TAG_BYTES
    assert ref._HDR_BYTE_PLANES == _format.GROUP_FLAG_BYTE_PLANES
    assert ref._HDR_TIME_UNIT_SHIFT == _format.GROUP_FLAG_TIME_UNIT_SHIFT
    assert ref._HDR_TIME_UNIT_MASK == _format.GROUP_FLAG_TIME_UNIT_MASK
    assert ref._HDR_GROUP_TIME_STEP == _format.GROUP_FLAG_GROUP_TIME_STEP
    assert ref._HDR_SERIES == _format.GROUP_FLAG_SERIES
    assert ref._HDR_RESERVED == _format.GROUP_FLAG_RESERVED
    assert ref._BLK_ORDER_MASK == _format.BLOCK_FLAG_ORDER
    assert ref._BLK_DECIMAL == _format.BLOCK_FLAG_DECIMAL
    assert ref._BLK_SAMPLE_CODES == _format.BLOCK_FLAG_SAMPLE_CODES
    assert ref._BLK_IRREGULAR_TIME == _format.BLOCK_FLAG_IRREGULAR_TIME
    assert ref._BLK_WIDE_TIME == _format.BLOCK_FLAG_WIDE_TIME
    assert ref._BLK_SCALED == _format.BLOCK_FLAG_SCALED
    assert ref._BLK_RESERVED == _format.BLOCK_FLAG_RESERVED
    assert ref._CODE_NAN == _format.CODE_NAN
    assert ref._CODE_ESCAPE == _format.CODE_ESCAPE
    assert ref._CODE_REPEAT_ESCAPE == _format.CODE_REPEAT_ESCAPE
    assert ref._TIME_UNITS == _format.TIME_UNIT_NAMES
    assert ref._INDEX_LIMIT == _format.INDEX_LIMIT
    assert ref._EXACT_INT_LIMIT == _format.EXACT_INT_LIMIT
    assert ref._INT64_MIN == _format.INT64_MIN
    assert ref._INT64_MAX == _format.INT64_MAX
    assert _format.E_MIN == -1074
    assert _format.E_MAX == 1023
    assert _format.P_MIN == -22
    assert _format.P_MAX == 22
    assert _format.SCALED_E_MIN == -1022
    assert _format.SCALED_E_MAX == 970
    assert _format.SCALED_P_MAX == 0


def test_bit_planes_use_the_vector_path_of_the_architecture():
    expected = {"arm64": "neon", "aarch64": "neon", "x86_64": "sse2", "AMD64": "sse2"}
    assert fluxcode_rs.simd_path() == expected.get(platform.machine(), "scalar")


@pytest.mark.parametrize("effort", range(MIN_EFFORT, MAX_EFFORT + 1))
def test_all_efforts_match_reference_decoder(effort):
    params = Params(effort=effort)
    for kind in KINDS:
        x = minute(kind, 1)[:5000]
        enc = fluxcode.encode_group(x, params, block_len=1000)
        _assert_matches_reference(enc.payload, f"{kind} effort={effort}")
        assert verify.encode_group(enc, x, params, block_len=1000) == []


def test_threads_give_the_serial_groups():
    series = [minute("random-walk", 1 + i)[:30_000] for i in range(4)] * 4
    params = Params(effort=5)
    serial = [
        fluxcode.encode(x, params, block_len=1000, blocks_per_group=60).payloads
        for x in series
    ]
    with ThreadPoolExecutor(8) as pool:
        parallel = list(
            pool.map(
                lambda x: (
                    fluxcode.encode(
                        x, params, block_len=1000, blocks_per_group=60
                    ).payloads
                ),
                series,
            )
        )
    assert parallel == serial


def test_rust_decode_threads_match_serial():
    """Concurrent Rust decode_group calls across threads match serial decoding."""
    payloads = [
        fluxcode.encode_group(
            minute("random-walk", 1 + i)[:10_000], block_len=1000
        ).payload
        for i in range(4)
    ] * 4
    serial = [fluxcode.decode_group(p).values for p in payloads]
    with ThreadPoolExecutor(8) as pool:
        parallel = list(pool.map(lambda p: fluxcode.decode_group(p).values, payloads))
    for a, b in zip(parallel, serial, strict=True):
        np.testing.assert_array_equal(a, b)


def test_pack_group_rejects_a_short_body_and_an_unknown_layout():
    with pytest.raises(ValueError, match="too short"):
        fluxcode_rs.pack_group(np.zeros(10, np.uint8), 1, 8, 1, 0, "best", True, [3])
    with pytest.raises(ValueError, match="layout"):
        fluxcode_rs.pack_group(
            np.zeros(17 + 16, np.uint8), 1, 8, 1, 0, "size", True, [3]
        )


def test_mismatched_rows_are_rejected():
    flags = np.zeros(2, np.uint8)
    sizes = np.array([3, 3], np.int64)
    with pytest.raises(ValueError, match="rows"):
        fluxcode_rs.compress_group(
            flags,
            sizes,
            np.zeros(2, np.int64),
            np.zeros(2, np.int64),
            np.zeros(2, np.int64),
            np.zeros(5, np.int16),
            np.zeros(6, np.uint8),
            np.zeros(0, np.float64),
            "heuristic",
            True,
            [3],
        )


def test_unknown_layout_is_rejected():
    flags = np.zeros(1, np.uint8)
    with pytest.raises(ValueError, match="layout"):
        fluxcode_rs.compress_group(
            flags,
            np.array([3], np.int64),
            np.zeros(1, np.int64),
            np.zeros(1, np.int64),
            np.zeros(1, np.int64),
            np.zeros(3, np.int16),
            np.zeros(3, np.uint8),
            np.zeros(0, np.float64),
            "size",
            True,
            [3],
        )


def test_rust_decode_matches_reference_across_all_modes():
    """Rust decode_group matches the pure-Python reference decoder bit-for-bit across all
    grid, escape, extreme-magnitude, and time modes.
    """
    rng = np.random.default_rng(19)
    cases = [
        fluxcode.encode_group(
            minute("noisy-sine", 1)[:5000], Params(effort=5), block_len=1000
        ).payload,
        fluxcode.encode_group(
            discrete_minute("sensor-0.1", 1)[:5000], Params(effort=1), block_len=1000
        ).payload,
        fluxcode.encode_blocks(
            np.array([np.nan, np.inf, -np.inf, 1.5, 2.5, 3.5, -9999.0, 4.5, 5.5]),
            [4, 0, 5],
            Params(effort=5),
        ).payload,
        fluxcode.encode_group(
            np.linspace(-1, 1, 2000) * np.finfo(np.float64).max,
            Params(noise_floor_sigma=0, effort=5),
            block_len=1000,
        ).payload,
    ]
    for x, times in _timed_inputs():
        cases.append(
            fluxcode.encode_group(
                x, Params(effort=5), block_len=500, times=times
            ).payload
        )
    # group_time_step trailer case
    seconds = np.sort(rng.choice(3600 * 6, 30, replace=False))
    times_ns = np.datetime64("2026-01-01", "ns") + seconds.astype("timedelta64[s]")
    gts_payload = fluxcode.encode_group(
        rng.normal(size=30), Params(effort=5), block_len=5, times=times_ns
    ).payload
    assert gts_payload[1] & _format.GROUP_FLAG_GROUP_TIME_STEP
    cases.append(gts_payload)

    for idx, payload in enumerate(cases):
        _assert_matches_reference(payload, f"case {idx}")


def test_rust_decode_raises_zstd_error_on_corrupt_frame():
    """Corrupt zstd frames raise zstandard.ZstdError from both Rust and reference decoders."""
    group = fluxcode.encode_group(np.arange(100.0), block_len=50).payload
    corrupt = group[: _format.HEADER_BYTES] + b"\xff\xfe\xfd\xfc\x00\x01\x02\x03"
    with pytest.raises(zstandard.ZstdError):
        fluxcode.decode_group(corrupt)
    with pytest.raises(zstandard.ZstdError):
        ref_decode_group(corrupt)

    empty = fluxcode.encode_blocks([], []).payload
    corrupt_empty = empty[:-1] + bytes([empty[-1] ^ 0xFF])
    truncated_empty = empty[:-1]
    trailing_empty = empty + b"\x00\x01"
    for bad in (corrupt_empty, truncated_empty, trailing_empty):
        with pytest.raises(zstandard.ZstdError):
            fluxcode.decode_group(bad)
        with pytest.raises(zstandard.ZstdError):
            ref_decode_group(bad)


def test_rust_updates_raise_zstd_error_on_corrupt_frame():
    """Corrupt zstd frames raise zstandard.ZstdError from Rust update / time_blocks paths."""
    start = np.datetime64("2026-01-01", "ms")
    dur = np.timedelta64(1, "s")
    times = start + np.arange(100, dtype=np.int64).astype("timedelta64[ms]")
    group = fluxcode.encode_time_blocks(
        np.arange(100.0), times, start_time=start, block_duration=dur
    ).payload
    corrupt = group[: _format.HEADER_BYTES] + b"\xff\xfe\xfd\xfc\x00\x01\x02\x03"
    with pytest.raises(zstandard.ZstdError):
        fluxcode.update(corrupt, {0: np.arange(10.0)}, times={0: times[:10]})
    with pytest.raises(zstandard.ZstdError):
        fluxcode.update_time_blocks(
            corrupt, np.arange(5.0), times[:5], start_time=start, block_duration=dur
        )
    with pytest.raises(zstandard.ZstdError):
        fluxcode.replace_time_blocks(
            corrupt,
            [0],
            np.arange(5.0),
            times[:5],
            start_time=start,
            block_duration=dur,
        )


def test_dbl_max_pairs_and_reference_parity():
    """DBL_MAX paired with 0.0, -0.0, 5e-324, 1.0, and -DBL_MAX encode/decode cleanly."""
    dbl_max = np.finfo(np.float64).max
    pairs = [
        (dbl_max, 0.0),
        (dbl_max, -0.0),
        (dbl_max, 5e-324),
        (dbl_max, 1.0),
        (dbl_max, -dbl_max),
    ]
    for a, b in pairs:
        for arr in (
            np.array([a, b], dtype=np.float64),
            np.array([b, a], dtype=np.float64),
            np.array([a, b, a, b, a, b, a, b, a, b], dtype=np.float64),
        ):
            for effort in (1, 5):
                params = Params(effort=effort)
                enc = fluxcode.encode_blocks(arr, [arr.size], params)
                _assert_matches_reference(enc.payload, f"pair=({a}, {b}) e={effort}")
                assert verify.encode_blocks(enc, arr, [arr.size], params) == []


def test_load_rust_raises_on_version_mismatch(monkeypatch):
    monkeypatch.setattr(fluxcode_rs, "INTERFACE_VERSION", -1)
    with pytest.raises(ImportError, match="does not match"):
        _compress._load_rust()
