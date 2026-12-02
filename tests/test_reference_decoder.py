# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Garry Boyer
"""Tests for the pure-Python reference decoder (``signewton.codec._reference_decoder``).

Verifies bit-for-bit agreement with the production decoder across all 27 golden cases,
every wire-format feature, 120 randomized differential cases, and every §7 validation
rejection rule.
"""

from __future__ import annotations

import struct

import numpy as np
import pytest
import zstandard

import signewton.codec
from signewton.codec import DecodedGroup, Params
from signewton.codec._reference_decoder import decode_group as ref_decode_group
from tests.test_golden import CASES

_ZSTD_COMPRESS = zstandard.ZstdCompressor()
_ZSTD_DECOMPRESS = zstandard.ZstdDecompressor()


def _assert_bit_identical(actual: DecodedGroup, expected: DecodedGroup) -> None:
    """Asserts two DecodedGroup results match bit-for-bit."""
    assert actual.values.dtype == np.float64
    assert expected.values.dtype == np.float64
    assert np.array_equal(actual.values, expected.values, equal_nan=True)
    finite_or_inf = ~np.isnan(expected.values)
    assert np.array_equal(
        actual.values[finite_or_inf].view(np.uint64),
        expected.values[finite_or_inf].view(np.uint64),
    )
    assert np.array_equal(actual.block_sizes, expected.block_sizes)
    if expected.times is None:
        assert actual.times is None
    else:
        assert actual.times is not None
        assert actual.times.dtype == expected.times.dtype
        assert np.array_equal(actual.times, expected.times)


def _check_payload(payload: bytes) -> DecodedGroup:
    """Decodes ``payload`` with both production and reference decoders and compares."""
    prod = signewton.codec.decode_group(payload)
    ref = ref_decode_group(payload)
    _assert_bit_identical(ref, prod)
    return ref


def _repack(header: bytes, body: bytes | bytearray) -> bytes:
    """Packs an 8-byte header and uncompressed body into a valid zstd block group."""
    return header + _ZSTD_COMPRESS.compress(bytes(body))


def _unpack_raw(payload: bytes) -> tuple[bytearray, bytearray]:
    """Splits a compressed block group into mutable (header, body) bytearrays."""
    return bytearray(payload[:8]), bytearray(_ZSTD_DECOMPRESS.decompress(payload[8:]))


# ---------------------------------------------------------------------------
# 1. All 27 golden cases
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("name", list(CASES))
def test_golden_cases_bit_identical(name: str) -> None:
    make, params, encoder = CASES[name]
    enc = encoder(make(), params)
    _check_payload(enc.payload)


# ---------------------------------------------------------------------------
# 2. Explicit coverage of every format feature
# ---------------------------------------------------------------------------


def test_grid_families_and_extremes() -> None:
    rng = np.random.default_rng(101)
    cases: list[tuple[np.ndarray, Params] | tuple[np.ndarray, Params, float]] = [
        # Binary grid
        (np.linspace(-50.0, 50.0, 256), Params(grids="binary")),
        # Decimal grids (negative and positive exponents)
        (np.round(rng.uniform(-100, 100, 300), 3), Params(grids="decimal")),
        (
            rng.integers(-500, 500, 300).astype(np.float64) * 1000.0,
            Params(grids="decimal"),
        ),
        # GCD-scaled decimal (0.05 step)
        (
            rng.integers(-200, 200, 256).astype(np.float64) * 0.05,
            Params(grids="rational"),
        ),
        # Rational ADC counts (10 V / 4095) and °C -> °F affine conversion
        (
            rng.integers(0, 4096, 256).astype(np.float64) * (10.0 / 4095.0),
            Params(grids="rational"),
        ),
        (
            32.0 + 0.18 * rng.integers(-100, 500, 256).astype(np.float64),
            Params(grids="rational"),
        ),
        (rng.integers(-50, 50, 128).astype(np.float64) / 3.0, Params(grids="rational")),
        # Tolerance-scaled
        (
            np.sin(np.linspace(0, 20, 400)),
            Params(grids="rational"),
            0.03,
        ),
        # Subnormals
        (
            rng.integers(-100, 100, 128).astype(np.float64) * 5e-324,
            Params(grids="binary"),
        ),
        (np.array([0.0, 1e-315, -1e-315, 2.2e-308, 0.0, 5e-324]), Params()),
        # Wide exponents near ±DBL_MAX (e >= 971)
        (
            np.array([-1.7976931348623157e308, 0.0, 1.7976931348623157e308] * 40),
            Params(grids="binary"),
        ),
        (
            rng.uniform(-1.0, 1.0, 200) * 1.79e308,
            Params(min_quantize_bits=6, max_quantize_bits=10),
        ),
    ]
    for case in cases:
        values, params = case[0], case[1]
        tol = case[2] if len(case) > 2 else 0.0
        enc = signewton.codec.encode_group(
            values, params, block_len=64, absolute_tolerance=tol
        )
        _check_payload(enc.payload)


def test_exceptions_escapes_and_repeats() -> None:
    rng = np.random.default_rng(202)
    x = np.sin(np.linspace(0, 10, 512)) * 0.5
    x[0:5] = np.nan
    x[10:15] = np.inf
    x[20:25] = -np.inf
    x[50:56] = -9999.0  # repeated finite outlier -> CODE_ESCAPE + CODE_REPEAT_ESCAPE
    x[100] = 1e6  # single finite outlier
    x[256:320] = np.nan  # all-NaN block
    x[320:384] = np.inf  # all-+inf block
    x[400] = rng.uniform(1e5, 2e5)
    enc = signewton.codec.encode_group(x, Params(), block_len=64)
    _check_payload(enc.payload)


def test_empty_and_short_blocks_and_efforts() -> None:
    rng = np.random.default_rng(303)
    # Empty group (0 blocks), untimed and timed
    enc_empty = signewton.codec.encode_blocks(np.empty(0), [], Params())
    _check_payload(enc_empty.payload)
    enc_empty_t = signewton.codec.encode_blocks(
        np.empty(0), [], Params(), times=np.empty(0, dtype="datetime64[ms]")
    )
    _check_payload(enc_empty_t.payload)

    # Short blocks (0..9) + longer block across all efforts 1..9
    sizes = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 0, 16, 65]
    values = rng.normal(10.0, 2.0, sum(sizes))
    seen_layouts: set[bool] = set()
    for effort in range(1, 10):
        enc = signewton.codec.encode_blocks(values, sizes, Params(), effort=effort)
        seen_layouts.add(bool(enc.payload[1] & 0x01))
        _check_payload(enc.payload)
    # Also force both bit-plane and byte-plane layouts directly via a wider signal
    wide_sig = rng.uniform(-1000.0, 1000.0, 512)
    for effort in (1, 9):
        enc = signewton.codec.encode_group(
            wide_sig, Params(), block_len=128, effort=effort
        )
        seen_layouts.add(bool(enc.payload[1] & 0x01))
        _check_payload(enc.payload)
    assert seen_layouts == {False, True}


@pytest.mark.parametrize("unit", ["s", "ms", "us", "ns"])
def test_all_time_units_and_group_time_step(unit: str) -> None:
    n = 128
    vals = np.linspace(0.0, 10.0, n)
    # Whole-1000 ticks trigger group_time_step when encoded in fine units
    ticks = (1_700_000_000_000 + np.arange(n, dtype=np.int64) * 1000).view(
        f"datetime64[{unit}]"
    )
    enc = signewton.codec.encode_blocks(
        vals, [0, 1, 2, 61, 0, 64], Params(), times=ticks
    )
    if unit == "ns":
        assert enc.payload[1] & 0x10  # group_time_step flag set
    _check_payload(enc.payload)


def test_irregular_wide_constant_and_rounded_times() -> None:
    rng = np.random.default_rng(404)
    # 1. Constant timestamps (step == 0), 1-sample, 2-sample huge delta (> INT64_MAX),
    #    irregular 32-bit, irregular 64-bit wide-time
    int64_max = (1 << 63) - 1
    b_const = np.full(10, 1000, dtype=np.int64)
    b_one = np.array([2000], dtype=np.int64)
    b_irreg32 = np.array([3000, 3010, 3020, 3070, 3080, 3090, 3100], dtype=np.int64)
    b_wide = np.array(
        [4000, 4001, 4002, 4002 + (1 << 40), 4003 + (1 << 40), 4004 + (1 << 40)],
        dtype=np.int64,
    )
    blocks_t = [b_const, b_one, b_irreg32, b_wide]
    sizes = [len(b) for b in blocks_t]
    ticks = np.concatenate(blocks_t).view("datetime64[ns]")
    enc = signewton.codec.encode_blocks(
        rng.normal(size=sum(sizes)), sizes, Params(), times=ticks
    )
    _check_payload(enc.payload)

    # 2-sample block spanning more than INT64_MAX
    huge_t = np.array([-(1 << 62), int64_max - 10], dtype=np.int64).view(
        "datetime64[s]"
    )
    enc_huge = signewton.codec.encode_blocks(
        np.array([1.0, 2.0]), [2], Params(), times=huge_t
    )
    _check_payload(enc_huge.payload)

    # Lossy time_error rounding
    jittered = (
        1_700_000_000_000_000
        + np.arange(300, dtype=np.int64) * 1000
        + rng.integers(-30, 31, 300)
    ).view("datetime64[us]")
    enc_rounded = signewton.codec.encode_group(
        rng.normal(size=300), Params(time_error=0.1), block_len=100, times=jittered
    )
    _check_payload(enc_rounded.payload)


def test_spec_worked_example_and_bit_order() -> None:
    """Verifies the exact wire-format worked example from docs/SPEC.md §8."""
    header = bytes.fromhex("01 08 03 00 14 00 00 00")
    body = bytearray(203)
    # block_flags: 00 10 00
    body[0:3] = bytes([0x00, 0x10, 0x00])
    # block_sizes: 8, 8, 4
    body[3:6] = bytes([8, 8, 4])
    # block_anchors: 2.5 (0x4004...), 2.25 (0x4002...), 3.0 (0x4008...)
    body[27 + 6 * 3 : 27 + 7 * 3] = bytes([0x04, 0x02, 0x08])
    body[27 + 7 * 3 : 27 + 8 * 3] = bytes([0x40, 0x40, 0x40])
    # time_starts: 1000 (0x03E8), 80 (0x50), 100 (0x64)
    body[51:54] = bytes([0xE8, 0x50, 0x64])
    body[54:57] = bytes([0x03, 0x00, 0x00])
    # time_steps: 10, 10, 10
    body[75:78] = bytes([10, 10, 10])
    # time_ref_quotients: 1, 1, 1
    body[99:102] = bytes([1, 1, 1])
    # time_residual_planes (offset 171): plane 2 = 0x08
    body[171 + 2] = 0x08

    decoded = _check_payload(_repack(header, body))
    assert np.array_equal(decoded.block_sizes, [8, 8, 4])
    expected_vals = np.array([2.5] * 8 + [2.25] * 8 + [3.0] * 4)
    assert np.array_equal(decoded.values, expected_vals)
    expected_ticks = np.array(
        [1000, 1010, 1020, 1030, 1040, 1050, 1060, 1070]
        + [1080, 1090, 1100, 1130, 1140, 1150, 1160, 1170]
        + [1180, 1190, 1200, 1210],
        dtype=np.int64,
    ).view("datetime64[ns]")
    assert decoded.times is not None
    assert np.array_equal(decoded.times, expected_ticks)


# ---------------------------------------------------------------------------
# 3. Randomized differential test (120 cases)
# ---------------------------------------------------------------------------


def test_randomized_differential_120_cases() -> None:
    rng = np.random.default_rng(2026)
    units = ("s", "ms", "us", "ns")
    grids_opts = ("binary", "decimal", "rational")

    for case_idx in range(120):
        num_blocks = int(rng.integers(0, 10))
        sizes = [
            int(rng.choice([0, 1, 2, 3, 7, 8, 9, 15, 32, 65]))
            for _ in range(num_blocks)
        ]
        total = sum(sizes)

        # Build heterogeneous values across blocks
        kind = case_idx % 6
        if kind == 0:
            vals = rng.normal(0.0, 100.0, total)
        elif kind == 1:
            vals = np.round(rng.uniform(-500.0, 500.0, total), int(rng.integers(1, 5)))
        elif kind == 2:
            vals = rng.integers(-500, 500, total).astype(np.float64) * (10.0 / 4095.0)
        elif kind == 3:
            vals = rng.uniform(-1.0, 1.0, total) * 1e308
        elif kind == 4:
            vals = rng.integers(-100, 100, total).astype(np.float64) * 1e-312
        else:
            vals = np.cumsum(rng.normal(0.0, 1.0, total))

        # Sprinkle non-finite and outlier values on half the cases
        if total > 0 and case_idx % 2 == 0:
            for _ in range(min(total, 5)):
                pos = int(rng.integers(0, total))
                vals[pos] = float(rng.choice([np.nan, np.inf, -np.inf, -99999.0]))

        min_bits = int(rng.integers(2, 10))
        max_bits = int(rng.integers(min_bits, 17))
        effort = int(rng.integers(1, 10))
        abs_tol = float(rng.choice([0.0, 0.0, 0.05]))
        params = Params(
            min_quantize_bits=min_bits,
            max_quantize_bits=max_bits,
            diff_orders=frozenset(
                rng.choice(
                    [0, 1, 2, 3], size=int(rng.integers(1, 5)), replace=False
                ).tolist()
            ),
            noise_floor_sigma=float(rng.choice([0.0, 0.25, 0.5])),
            grids=grids_opts[case_idx % 3],
            time_error=float(rng.choice([0.0, 0.0, 0.1])),
        )

        timed = case_idx % 3 != 0
        if timed:
            unit = units[case_idx % 4]
            if total == 0:
                times = np.empty(0, dtype=f"datetime64[{unit}]")
            else:
                step_mode = case_idx % 4
                if step_mode == 0:
                    deltas = np.full(total, 1000, dtype=np.int64)
                elif step_mode == 1:
                    deltas = rng.integers(0, 500, total, dtype=np.int64) * 10
                elif step_mode == 2:
                    deltas = rng.integers(1, 20, total, dtype=np.int64)
                    if total > 3:
                        deltas[total // 2] = 1 << 35  # force wide-time block
                else:
                    deltas = np.zeros(total, dtype=np.int64)
                deltas[0] = 0
                base = int(rng.integers(-1_000_000, 1_000_000))
                times = (base + np.cumsum(deltas)).view(f"datetime64[{unit}]")
            enc = signewton.codec.encode_blocks(
                vals,
                sizes,
                params,
                times=times,
                absolute_tolerance=abs_tol,
                effort=effort,
            )
        else:
            enc = signewton.codec.encode_blocks(
                vals, sizes, params, absolute_tolerance=abs_tol, effort=effort
            )

        _check_payload(enc.payload)

        # Exercise update splicing on every 5th non-empty case
        if num_blocks >= 2 and case_idx % 5 == 0 and not timed:
            updated = signewton.codec.update(
                enc.payload, {0: np.array([1.25, 2.5, np.nan, np.inf])}, params
            )
            _check_payload(updated.payload)


# ---------------------------------------------------------------------------
# 4. Corrupt payload & §7 validation rejection tests
# ---------------------------------------------------------------------------


def _make_base_untimed() -> bytes:
    return signewton.codec.encode_group(
        np.linspace(0.0, 10.0, 16), Params(), block_len=8
    ).payload


def _make_base_timed() -> bytes:
    ticks = (1_000_000 + np.arange(16, dtype=np.int64) * 1000).view("datetime64[ns]")
    return signewton.codec.encode_group(
        np.linspace(0.0, 10.0, 16), Params(), block_len=8, times=ticks
    ).payload


def test_reject_header_errors() -> None:
    good = _make_base_untimed()

    # Truncated header
    with pytest.raises(ValueError):
        ref_decode_group(good[:7])

    # Bad version
    for bad_ver in (0, 2, 255):
        bad = bytearray(good)
        bad[0] = bad_ver
        with pytest.raises(ValueError):
            ref_decode_group(bytes(bad))

    # Reserved header flags bits 6-7 (bit 5 marks a tagged group: test_tagged.py)
    for mask in (0x40, 0x80):
        bad = bytearray(good)
        bad[1] |= mask
        with pytest.raises(ValueError):
            ref_decode_group(bytes(bad))

    # Unknown time_unit > 4
    for tu in (5, 6, 7):
        bad = bytearray(good)
        bad[1] = tu << 1
        with pytest.raises(ValueError):
            ref_decode_group(bytes(bad))

    # group_time_step without time axis
    bad = bytearray(good)
    bad[1] = 0x10
    with pytest.raises(ValueError):
        ref_decode_group(bytes(bad))

    # num_samples > 2^26 or > 65535 * num_blocks
    hdr_over_cap = struct.pack("<BBHI", 1, 0, 2000, (1 << 26) + 1)
    with pytest.raises(ValueError):
        ref_decode_group(hdr_over_cap + good[8:])
    hdr_over_blocks = struct.pack("<BBHI", 1, 0, 1, 70_000)
    with pytest.raises(ValueError):
        ref_decode_group(hdr_over_blocks + good[8:])


def test_reject_zstd_errors() -> None:
    good = _make_base_untimed()

    # Corrupt zstd frame
    with pytest.raises(zstandard.ZstdError):
        ref_decode_group(good[:8] + b"\x00\x01\x02\x03\x04\x05\x06\x07")

    # Missing content size in zstd frame header (streaming compress without size)
    hdr, body = _unpack_raw(good)
    cctx = zstandard.ZstdCompressor()
    chunks: list[bytes] = []
    with cctx.stream_writer(_ListWriter(chunks), size=-1) as writer:  # type: ignore[arg-type]  # ty: ignore[invalid-argument-type]
        writer.write(bytes(body))
    no_size_payload = bytes(hdr) + b"".join(chunks)
    with pytest.raises(ValueError):
        ref_decode_group(no_size_payload)

    # Content size outside [min_size, max_size]
    with pytest.raises(ValueError):
        ref_decode_group(_repack(bytes(hdr), b"\x00" * 5))
    with pytest.raises(ValueError):
        ref_decode_group(_repack(bytes(hdr), bytes(body) + b"\x00" * 10_000))


class _ListWriter:
    def __init__(self, out: list[bytes]) -> None:
        self._out = out

    def write(self, data: bytes) -> int:
        self._out.append(bytes(data))
        return len(data)


def test_reject_body_size_and_escape_errors() -> None:
    hdr, body = _unpack_raw(_make_base_untimed())
    # sum(block_sizes) != num_samples
    bad = bytearray(body)
    bad[2] = 7  # block 0 size 7 instead of 8 -> sum 15 != 16
    with pytest.raises(ValueError):
        ref_decode_group(_repack(bytes(hdr), bad))

    # Extra trailing bytes (escaped_values mismatch)
    with pytest.raises(ValueError):
        ref_decode_group(_repack(bytes(hdr), bytes(body) + b"\x00" * 8))

    # Repeat-escape (11b) before first escape (10b)
    esc_enc = signewton.codec.encode_group(
        np.array([1.0, 2.0, np.inf, 3.0, 4.0, 5.0, 6.0, 7.0]), Params(), block_len=8
    ).payload
    ehdr, ebody = _unpack_raw(esc_enc)
    # 1 block of 8 samples: metadata=17, residuals=16, code_planes=2 (offsets 33, 34)
    # Turn sample 0 into CODE_REPEAT_ESCAPE (bit0=1, bit1=1)
    ebody[33] |= 0x01
    ebody[34] |= 0x01
    with pytest.raises(ValueError):
        ref_decode_group(_repack(bytes(ehdr), ebody))


def test_reject_per_block_metadata_errors() -> None:
    # 1-block untimed binary group (8 samples): offsets
    # flags=0, size=1..2, exp=3..4, scale=5..8, anchor=9..16
    base = signewton.codec.encode_group(
        np.linspace(0.0, 7.0, 8), Params(grids="binary"), block_len=8
    ).payload
    hdr, body = _unpack_raw(base)

    # Reserved block flag bit 7
    b = bytearray(body)
    b[0] |= 0x80
    with pytest.raises(ValueError):
        ref_decode_group(_repack(bytes(hdr), b))

    # Irregular time flag without time axis
    b = bytearray(body)
    b[0] |= 0x10
    with pytest.raises(ValueError):
        ref_decode_group(_repack(bytes(hdr), b))

    # Wide time flag without irregular flag
    thdr, tbody = _unpack_raw(_make_base_timed())
    b = bytearray(tbody)
    b[0] = (b[0] & ~0x10) | 0x20
    with pytest.raises(ValueError):
        ref_decode_group(_repack(bytes(thdr), b))

    # Binary exponent out of [-1074, 1023]
    for bad_exp in (-1075, 1024):
        b = bytearray(body)
        b[3], b[4] = struct.pack("<h", bad_exp)
        with pytest.raises(ValueError):
            ref_decode_group(_repack(bytes(hdr), b))

    # Non-finite power-of-two anchor (NaN / +inf)
    for bad_anchor in (float("nan"), float("inf")):
        b = bytearray(body)
        b[9:17] = struct.pack("<d", bad_anchor)
        with pytest.raises(ValueError):
            ref_decode_group(_repack(bytes(hdr), b))

    # Non-zero scale on unscaled block
    b = bytearray(body)
    b[5] = 1
    with pytest.raises(ValueError):
        ref_decode_group(_repack(bytes(hdr), b))

    # Decimal exponent out of [-22, 22] and anchor |K0| >= 2^52
    b = bytearray(body)
    b[0] = 0x04  # decimal
    b[3], b[4] = struct.pack("<h", 23)
    b[9:17] = struct.pack("<q", 0)
    with pytest.raises(ValueError):
        ref_decode_group(_repack(bytes(hdr), b))

    b = bytearray(body)
    b[0] = 0x04
    b[3], b[4] = struct.pack("<h", 0)
    b[9:17] = struct.pack("<q", 1 << 52)
    with pytest.raises(ValueError):
        ref_decode_group(_repack(bytes(hdr), b))

    # Scaled grid errors: N=0, D=0, scaled decimal D*5^(-p) >= 2^53, scaled binary exp > 970
    for flags, exp, scale in (
        (0x40, 0, 1 << 16),  # N = 0
        (0x40, 0, 1),  # D = 0
        (0x40, 971, 1 | (1 << 16)),  # scaled binary exp > 970
        (0x44, 1, 1 | (1 << 16)),  # scaled decimal exp > 0
        (0x44, -22, 1 | (4 << 16)),  # 4 * 5^22 >= 2^53
    ):
        b = bytearray(body)
        b[0] = flags
        b[3], b[4] = struct.pack("<h", exp)
        b[5:9] = struct.pack("<I", scale)
        b[9:17] = struct.pack("<q", 0)
        with pytest.raises(ValueError):
            ref_decode_group(_repack(bytes(hdr), b))

    # Empty block with non-zero metadata
    empty_blk = signewton.codec.encode_blocks(np.empty(0), [0], Params()).payload
    ehdr, ebody = _unpack_raw(empty_blk)
    for byte_pos in (0, 3, 5, 9):
        b = bytearray(ebody)
        b[byte_pos] = 1
        with pytest.raises(ValueError):
            ref_decode_group(_repack(bytes(ehdr), b))


def test_reject_time_errors() -> None:
    # 2-block timed group (sizes 8, 8) with group_time_step
    base = _make_base_timed()
    hdr, body = _unpack_raw(base)
    assert hdr[1] & 0x10  # has group_time_step trailer

    # group_time_step < 2
    for bad_q in (0, 1):
        b = bytearray(body)
        b[-8:] = struct.pack("<Q", bad_q)
        with pytest.raises(ValueError):
            ref_decode_group(_repack(bytes(hdr), b))

    # group_time_step multiplication overflows uint64 on time_step
    b = bytearray(body)
    b[-8:] = struct.pack("<Q", 1 << 60)
    with pytest.raises(ValueError):
        ref_decode_group(_repack(bytes(hdr), b))

    # Build a clean 2-block timed group WITHOUT group_time_step (step = 1)
    ticks = (1_000 + np.arange(16, dtype=np.int64)).view("datetime64[ns]")
    t2 = signewton.codec.encode_group(
        np.zeros(16), Params(), block_len=8, times=ticks
    ).payload
    thdr, tbody = _unpack_raw(t2)
    assert not (thdr[1] & 0x10)
    # 2 blocks: time_starts at 34..49, time_steps at 50..65, time_refs at 66..81

    def _set_col_i64(buf: bytearray, col_start: int, blk: int, val: int) -> None:
        raw = struct.pack("<q", val)
        for k in range(8):
            buf[col_start + k * 2 + blk] = raw[k]

    def _set_col_u64(buf: bytearray, col_start: int, blk: int, val: int) -> None:
        raw = struct.pack("<Q", val)
        for k in range(8):
            buf[col_start + k * 2 + blk] = raw[k]

    # First block start == INT64_MIN
    b = bytearray(tbody)
    _set_col_i64(b, 34, 0, -(1 << 63))
    with pytest.raises(ValueError):
        ref_decode_group(_repack(bytes(thdr), b))

    # Block 1 start delta overflows INT64_MAX
    b = bytearray(tbody)
    _set_col_u64(b, 34, 1, (1 << 63) - 1)
    with pytest.raises(ValueError):
        ref_decode_group(_repack(bytes(thdr), b))

    # Negative time_step
    b = bytearray(tbody)
    _set_col_i64(b, 50, 0, -1)
    with pytest.raises(ValueError):
        ref_decode_group(_repack(bytes(thdr), b))

    # Regular block timestamp overflow past INT64_MAX
    b = bytearray(tbody)
    _set_col_i64(b, 50, 0, (1 << 62))
    with pytest.raises(ValueError):
        ref_decode_group(_repack(bytes(thdr), b))

    # 1-sample block with non-zero step or ref
    one_t = signewton.codec.encode_blocks(
        np.array([1.0]), [1], Params(), times=np.array([100], dtype="datetime64[ns]")
    ).payload
    ohdr, obody = _unpack_raw(one_t)
    # 1 block: time_starts=17..24, time_steps=25..32, time_refs=33..40
    for pos in (25, 33):
        b = bytearray(obody)
        b[pos] = 1
        with pytest.raises(ValueError):
            ref_decode_group(_repack(bytes(ohdr), b))

    # Irregular block: sample-0 residual != 0, and wide-time with zero upper planes
    irreg_ticks = np.array(
        [100, 101, 102, 102 + (1 << 35), 103 + (1 << 35)], dtype=np.int64
    ).view("datetime64[ns]")
    wide_enc = signewton.codec.encode_blocks(
        np.zeros(5), [5], Params(), times=irreg_ticks
    ).payload
    whdr, wbody = _unpack_raw(wide_enc)
    # 1 block of 5 samples (p=1): metadata=41, residuals=16, time_low=32 (57..88), time_high=32 (89..120)
    # Set bit 0 (sample 0) in plane 0 of time_low
    b = bytearray(wbody)
    b[57] |= 0x01
    with pytest.raises(ValueError):
        ref_decode_group(_repack(bytes(whdr), b))

    # Zero out all upper planes (32..63) of a wide-time block
    b = bytearray(wbody)
    b[89:121] = bytes(32)
    with pytest.raises(ValueError):
        ref_decode_group(_repack(bytes(whdr), b))
