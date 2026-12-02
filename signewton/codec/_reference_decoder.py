# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Garry Boyer
"""Self-contained pure-Python + NumPy reference decoder ("living spec") for
``signewton.codec``.

Implements the entire normative wire format in ``docs/SPEC.md`` (§1–§8) using only the
Python standard library, ``zstandard`` for frame decompression, and ``numpy`` for array
decoding. Read top-to-bottom as a portable specification when implementing a reader in
another language.
"""

from __future__ import annotations

import math
import struct
import sys
from typing import NamedTuple

import numpy as np
import zstandard

from ._types import DecodedGroup


class DecodedWithMetadata(NamedTuple):
    """Decoded block group with per-block wire-format metadata and escape masks."""

    unit: int
    sizes: np.ndarray
    offsets: np.ndarray
    flags: np.ndarray
    exponents: np.ndarray
    scales: np.ndarray
    values: np.ndarray
    ticks: np.ndarray | None
    escaped: np.ndarray
    escaped_samples: np.ndarray
    tags: tuple[str, ...] | None = None
    series_block_counts: np.ndarray | None = None

    @property
    def num_blocks(self) -> int:
        return int(self.sizes.shape[0])


# Wire-format constants (SPEC.md §1–§6).
_FORMAT_VERSION, _MAX_GROUP_SAMPLES, _MAX_BLOCK_LEN = 1, 1 << 26, 0xFFFF
_HEADER = struct.Struct("<BBHI")  # version, flags, num_blocks, num_samples
# Header flags (§1): bit 0 byte_planes, bits 1–3 time_unit, bit 4 group_time_step,
# bit 5 tagged (uint16 num_series follows the 8-byte header, series table opens body).
_HDR_BYTE_PLANES, _HDR_TIME_UNIT_SHIFT, _HDR_TIME_UNIT_MASK = 0x01, 1, 0x0E
_HDR_GROUP_TIME_STEP, _HDR_SERIES, _HDR_RESERVED = 0x10, 0x20, 0xC0
_MAX_TAG_BYTES = 255
# Block flags (§3): 0–1 order, 2 decimal, 3 codes, 4 irregular, 5 wide, 6 scaled.
_BLK_ORDER_MASK, _BLK_DECIMAL, _BLK_SAMPLE_CODES = 0x03, 0x04, 0x08
_BLK_IRREGULAR_TIME, _BLK_WIDE_TIME, _BLK_SCALED, _BLK_RESERVED = 0x10, 0x20, 0x40, 0x80
# Two-bit exception codes (§4): 00 on-grid, 01 NaN, 10 escape, 11 repeat escape.
_CODE_NAN, _CODE_ESCAPE, _CODE_REPEAT_ESCAPE = 1, 2, 3
_TIME_UNITS = {1: "s", 2: "ms", 3: "us", 4: "ns"}
_INDEX_LIMIT, _EXACT_INT_LIMIT, _DBL_MAX = 1 << 52, 1 << 53, sys.float_info.max
_INT64_MIN, _INT64_MAX, _U64_MAX = -(1 << 63), (1 << 63) - 1, (1 << 64) - 1
_ZSTD = zstandard.ZstdDecompressor()


def _to_i64(u: int) -> int:
    return u - (1 << 64) if u >= (1 << 63) else u


def _read_col(
    body: np.ndarray, start: int, count: int, width: int, *, signed: bool = False
) -> np.ndarray:
    """Reads ``count`` little-endian integers from ``width`` byte planes (§2)."""
    if count == 0:
        return np.empty(0, dtype=np.int64 if signed else np.uint64)
    planes = body[start : start + width * count].reshape(width, count)
    out = np.zeros(count, dtype=np.uint64)
    for k in range(width):
        out |= planes[k].astype(np.uint64) << np.uint64(8 * k)
    if signed and width < 8:
        shift = np.uint64(64 - 8 * width)
        return (out << shift).view(np.int64) >> np.int64(shift)
    return out.view(np.int64) if signed else out


def _unpack_planes(
    body: np.ndarray,
    start: int,
    stride: int,
    planes: int,
    dtype: type[np.uint8] | type[np.uint16] | type[np.uint32],
) -> np.ndarray:
    """Unpacks ``planes`` bit planes (8 samples/byte, LSB first) across all blocks."""
    out = np.zeros(8 * stride, dtype=dtype)
    if stride == 0:
        return out
    for j in range(planes):
        plane = body[start + j * stride : start + (j + 1) * stride]
        if plane.any():
            bits = np.unpackbits(plane, bitorder="little")
            out |= np.left_shift(bits.astype(dtype), j)
    return out


def _parse_series_table(
    body: np.ndarray, num_series: int, num_blocks: int
) -> tuple[tuple[str, ...], np.ndarray, tuple[bool, ...], int]:
    """Parses the series table (§2): uint16 block counts (byte-planed),
    per-series layout bitmask (ceil(num_series / 8) bytes, LSB first, 1 = byte
    planes, 0 = bit planes), then each tag's UTF-8 bytes and a NUL.
    Returns (tags, block_counts, series_byte_planes, table_bytes)."""
    counts_len = 2 * num_series
    layouts_len = (num_series + 7) // 8
    fixed_len = counts_len + layouts_len
    if body.shape[0] < fixed_len:
        raise ValueError("body shorter than its series table")
    counts = _read_col(body, 0, num_series, 2).astype(np.int64)
    if int(counts.sum()) != num_blocks:
        raise ValueError("series block counts don't add up to num_blocks")
    layouts = body[counts_len:fixed_len]
    rem = num_series % 8
    if rem and (int(layouts[-1]) >> rem) != 0:
        raise ValueError("series table layout bitmask has non-zero padding bits")
    series_byte_planes = tuple(
        bool((int(layouts[s // 8]) >> (s % 8)) & 1) for s in range(num_series)
    )
    raw = body[: fixed_len + num_series * (_MAX_TAG_BYTES + 1)].tobytes()
    pos, tags = fixed_len, []
    for _ in range(num_series):
        end = raw.find(b"\0", pos, pos + _MAX_TAG_BYTES + 1)
        if end <= pos:
            raise ValueError("series tag empty, unterminated or over 255 bytes")
        try:
            tags.append(raw[pos:end].decode("utf-8"))
        except UnicodeDecodeError as exc:
            raise ValueError("series tag is not valid UTF-8") from exc
        pos = end + 1
    if len(set(tags)) != num_series:
        raise ValueError("series tags are not unique")
    return tuple(tags), counts, series_byte_planes, pos


def _parse_header_and_decompress(
    payload: bytes,
) -> tuple[int, int, bool, int, bool, int, np.ndarray]:
    """Validates the header and zstd content-size bounds, then decompresses."""
    if len(payload) < _HEADER.size:
        raise ValueError("block group shorter than 8-byte header")
    version, flags, num_blocks, num_samples = _HEADER.unpack_from(payload)
    time_unit = (flags & _HDR_TIME_UNIT_MASK) >> _HDR_TIME_UNIT_SHIFT
    has_group_step = bool(flags & _HDR_GROUP_TIME_STEP)
    if version != _FORMAT_VERSION or (flags & _HDR_RESERVED) or time_unit > 4:
        raise ValueError("invalid header version, reserved flags, or time unit")
    if has_group_step and time_unit == 0:
        raise ValueError("header sets group_time_step without a time axis")
    if num_samples > min(_MAX_GROUP_SAMPLES, num_blocks * _MAX_BLOCK_LEN):
        raise ValueError("header sample count exceeds format limit")
    num_series, header_len = 0, _HEADER.size
    if flags & _HDR_SERIES:
        if flags & _HDR_BYTE_PLANES:
            raise ValueError("tagged block group header must not set byte_planes flag")
        if len(payload) < header_len + 2:
            raise ValueError("tagged block group shorter than its 10-byte header")
        num_series = int.from_bytes(payload[header_len : header_len + 2], "little")
        header_len += 2
        if not num_series:
            raise ValueError("tagged block group header has no series")

    has_time = time_unit != 0
    frame = memoryview(payload)[header_len:]
    content_size = zstandard.frame_content_size(frame)
    if content_size < 0:
        raise ValueError("zstd frame missing uncompressed content size")
    cols = num_blocks * (17 + (24 if has_time else 0))
    layout_bytes = (num_series + 7) // 8
    min_size = num_series * 4 + layout_bytes + cols + 16 * ((num_samples + 7) // 8)
    max_p = min(num_samples, (num_samples + 7 * num_blocks) // 8)
    max_size = (
        num_series * (2 + _MAX_TAG_BYTES + 1)
        + layout_bytes
        + cols
        + max_p * (18 + (64 if has_time else 0))
        + 8 * num_samples
        + (8 if has_time else 0)
    )
    if not (min_size <= content_size <= max_size):
        raise ValueError("zstd content size outside plausible body bounds")

    # Decompress via decompressobj so 0-byte frames and trailing bytes are validated.
    dobj = _ZSTD.decompressobj()
    raw = dobj.decompress(frame)
    if not dobj.eof or dobj.unused_data:
        raise zstandard.ZstdError("zstd frame truncated or has trailing data")
    if len(raw) != content_size:
        raise ValueError("decompressed body length does not match frame content size")
    return (
        num_blocks,
        num_samples,
        bool(flags & _HDR_BYTE_PLANES),
        time_unit,
        has_group_step,
        num_series,
        np.frombuffer(raw, dtype=np.uint8),
    )


def _validate_metadata(
    block_flags: list[int],
    block_sizes: list[int],
    exponents: list[int],
    scales: list[int],
    anchors: list[int],
    has_time: bool,
) -> None:
    """Validates per-block flags, exponents, scales, and anchors (§3, §7)."""
    for b, n_b in enumerate(block_sizes):
        flags, exp, scale, anchor = block_flags[b], exponents[b], scales[b], anchors[b]
        if n_b == 0:
            if flags or exp or scale or anchor:
                raise ValueError(f"block {b}: empty block has non-zero metadata")
            continue
        irregular = bool(flags & _BLK_IRREGULAR_TIME)
        if (
            (flags & _BLK_RESERVED)
            or (irregular and not has_time)
            or ((flags & _BLK_WIDE_TIME) and not irregular)
        ):
            raise ValueError(f"block {b}: invalid block_flags {flags:#04x}")

        is_decimal = bool(flags & _BLK_DECIMAL)
        if flags & _BLK_SCALED:
            num, den = scale & 0xFFFF, scale >> 16
            if num == 0 or den == 0 or not (-_INDEX_LIMIT < anchor < _INDEX_LIMIT):
                raise ValueError(f"block {b}: invalid scaled grid scale or anchor")
            if is_decimal:
                if not (-22 <= exp <= 0 and den * (5**-exp) < _EXACT_INT_LIMIT):
                    raise ValueError(f"block {b}: invalid scaled decimal parameters")
            elif not (-1022 <= exp <= 970):
                raise ValueError(f"block {b}: invalid scaled binary exponent {exp}")
            continue

        if scale != 0:
            raise ValueError(f"block {b}: unscaled block has non-zero grid_scales")
        if is_decimal:
            if not (-22 <= exp <= 22) or not (-_INDEX_LIMIT < anchor < _INDEX_LIMIT):
                raise ValueError(f"block {b}: invalid decimal exponent or anchor")
        elif not (-1074 <= exp <= 1023) or not math.isfinite(
            struct.unpack("<d", struct.pack("<q", anchor))[0]
        ):
            raise ValueError(f"block {b}: invalid power-of-two exponent or anchor")


def _decode_block_values(
    u: np.ndarray, flags: int, exp: int, scale: int, anchor_i64: int
) -> np.ndarray:
    """Un-zigzags, integrates mod 2^16, and dequantizes one block (§5)."""
    u64 = u.astype(np.int64)
    v = (u64 >> 1) ^ -(u64 & 1)
    order = flags & _BLK_ORDER_MASK
    if order:
        for _ in range(order):
            v = np.cumsum(v) & 0xFFFF
        q = ((v + 32768) & 0xFFFF) - 32768
    else:
        q = v

    is_decimal = bool(flags & _BLK_DECIMAL)
    if flags & _BLK_SCALED:
        num, den = scale & 0xFFFF, scale >> 16
        if is_decimal:
            divisor = den * (10.0**-exp)
            return np.asarray((anchor_i64 + num * q).astype(np.float64) / divisor)
        step = math.ldexp(1.0, exp)
        return np.asarray(((anchor_i64 + num * q).astype(np.float64) * step) / den)
    if is_decimal:
        if exp < 0:
            return np.asarray((anchor_i64 + q).astype(np.float64) / (10.0**-exp))
        return np.asarray((anchor_i64 + q).astype(np.float64) * (10.0**exp))

    anchor_f64 = struct.unpack("<d", struct.pack("<q", anchor_i64))[0]
    if exp >= 971:
        # Half-scale clamping prevents intermediate overflow near ±DBL_MAX (§5).
        half_step, half_a = math.ldexp(1.0, exp - 1), 0.5 * anchor_f64
        with np.errstate(over="ignore"):
            clamped = np.clip(
                2.0 * (half_a + q.astype(np.float64) * half_step),
                -_DBL_MAX,
                _DBL_MAX,
            )
        return np.asarray(np.where(q == 0, anchor_f64, clamped), dtype=np.float64)
    step = math.ldexp(1.0, exp)
    return np.asarray(anchor_f64 + q.astype(np.float64) * step)


def _decode_times(
    body: np.ndarray,
    num_blocks: int,
    num_samples: int,
    block_flags: list[int],
    block_sizes: list[int],
    time_low_start: int,
    total_irreg_p: int,
    total_wide_p: int,
    group_step: int,
    chain_restarts: set[int],
) -> np.ndarray:
    """Validates and reconstructs exact int64 timestamps for all blocks (§6, §7). The
    time_starts chain restarts at the first block of every series."""
    raw_starts = _read_col(body, 17 * num_blocks, num_blocks, 8).tolist()
    raw_steps = _read_col(body, 25 * num_blocks, num_blocks, 8).tolist()
    refs = _read_col(body, 33 * num_blocks, num_blocks, 8).tolist()

    time_low_all = _unpack_planes(body, time_low_start, total_irreg_p, 32, np.uint32)
    time_high_start = time_low_start + 32 * total_irreg_p
    time_high_all = _unpack_planes(body, time_high_start, total_wide_p, 32, np.uint32)

    ticks = np.empty(num_samples, dtype=np.int64)
    seen_nonempty = False
    prev_start = irreg_off = wide_off = sample_off = 0
    u64_max = np.uint64(_U64_MAX)
    for b, n_b in enumerate(block_sizes):
        if b in chain_restarts:
            seen_nonempty = False
        flags = block_flags[b]
        raw_start, raw_step, ref = raw_starts[b], raw_steps[b], refs[b]
        if n_b == 0:
            if raw_start or raw_step or ref:
                raise ValueError(f"block {b}: empty block has non-zero time columns")
            continue

        if not seen_nonempty:
            start = _to_i64(raw_start)
            if start == _INT64_MIN:
                raise ValueError(f"block {b}: start timestamp is INT64_MIN (NaT)")
        else:
            delta = raw_start * group_step
            if delta > _U64_MAX or prev_start + delta > _INT64_MAX:
                raise ValueError(f"block {b}: start timestamp overflows int64")
            start = prev_start + delta
        prev_start, seen_nonempty = start, True

        scaled_step = raw_step * group_step
        if scaled_step > _U64_MAX:
            raise ValueError(f"block {b}: group_time_step overflows time_step")
        step = _to_i64(scaled_step)
        irregular = bool(flags & _BLK_IRREGULAR_TIME)
        wide = bool(flags & _BLK_WIDE_TIME)
        if n_b == 1:
            if step != 0 or ref != 0 or irregular:
                raise ValueError(f"block {b}: invalid 1-sample time metadata")
            ticks[sample_off] = start
            sample_off += 1
            continue
        if step < 0 or (irregular and step == 0):
            raise ValueError(f"block {b}: invalid time_step {step}")

        u_start = np.uint64(start & _U64_MAX)
        if not irregular:
            inc = ref * step
            if step != 0 and start + (n_b - 1) * inc > _INT64_MAX:
                raise ValueError(f"block {b}: regular timestamps overflow int64")
            with np.errstate(over="ignore"):
                ticks[sample_off : sample_off + n_b] = (
                    u_start + np.arange(n_b, dtype=np.uint64) * np.uint64(inc)
                ).view(np.int64)
            sample_off += n_b
            continue

        p_b = (n_b + 7) // 8
        t_res = time_low_all[8 * irreg_off : 8 * irreg_off + n_b].astype(np.uint64)
        irreg_off += p_b
        if wide:
            t_hi = time_high_all[8 * wide_off : 8 * wide_off + n_b]
            wide_off += p_b
            if not t_hi.any():
                raise ValueError(f"block {b}: wide-time block has zero upper planes")
            t_res |= t_hi.astype(np.uint64) << np.uint64(32)
        if t_res[0] != 0:
            raise ValueError(f"block {b}: sample-0 time residual must be 0")

        r = t_res[1:]
        mask = (r & np.uint64(1)) * u64_max
        with np.errstate(over="ignore"):
            quotients = np.uint64(ref) + ((r >> np.uint64(1)) ^ mask)
            q_sum = np.cumsum(quotients, dtype=np.uint64)
        max_total_q = (_INT64_MAX - start) // step
        if (q_sum.size > 1 and bool((q_sum[1:] < q_sum[:-1]).any())) or int(
            q_sum[-1]
        ) > max_total_q:
            raise ValueError(f"block {b}: irregular timestamp overflows int64")
        ticks[sample_off] = start
        with np.errstate(over="ignore"):
            ticks[sample_off + 1 : sample_off + n_b] = (
                u_start + q_sum * np.uint64(step)
            ).view(np.int64)
        sample_off += n_b
    return ticks


def decode_detailed(payload: bytes) -> DecodedWithMetadata:
    """Decodes a self-describing ``signewton.codec`` group with wire-format metadata."""
    (
        num_blocks,
        num_samples,
        byte_planes,
        time_unit,
        has_group_step,
        num_series,
        body,
    ) = _parse_header_and_decompress(payload)
    has_time = time_unit != 0
    tags: tuple[str, ...] | None = None
    series_counts: np.ndarray | None = None
    series_byte_planes: tuple[bool, ...] | None = None
    chain_restarts: set[int] = set()
    if num_series:
        tags, series_counts, series_byte_planes, table_len = _parse_series_table(
            body, num_series, num_blocks
        )
        body = body[table_len:]
        firsts = np.concatenate([[0], np.cumsum(series_counts)[:-1]])
        chain_restarts = {int(b) for b in firsts if int(b) < num_blocks}
    if body.shape[0] < 3 * num_blocks:
        raise ValueError("decompressed body shorter than declared block metadata")

    # 1. Read per-block metadata columns (§2, §3).
    flags_arr = body[:num_blocks]
    block_flags = flags_arr.tolist()
    sizes_arr = _read_col(body, num_blocks, num_blocks, 2).astype(np.int64)
    block_sizes = sizes_arr.tolist()
    if int(sizes_arr.sum()) != num_samples:
        raise ValueError("sum of block_sizes does not match header num_samples")
    exp_arr = _read_col(body, 3 * num_blocks, num_blocks, 2, signed=True)
    scales_arr = _read_col(body, 5 * num_blocks, num_blocks, 4).astype(np.int64)
    anchors_arr = _read_col(body, 9 * num_blocks, num_blocks, 8, signed=True)
    exponents = exp_arr.tolist()
    scales = scales_arr.tolist()
    anchors = anchors_arr.tolist()

    # 2. Compute exact plane offsets and validate body length + trailers (§2, §7).
    plane_counts_arr = (sizes_arr + 7) // 8
    plane_counts = plane_counts_arr.tolist()
    total_p = int(plane_counts_arr.sum())
    total_code_p = int(plane_counts_arr[(flags_arr & _BLK_SAMPLE_CODES) != 0].sum())
    total_irreg_p = int(plane_counts_arr[(flags_arr & _BLK_IRREGULAR_TIME) != 0].sum())
    total_wide_p = int(plane_counts_arr[(flags_arr & _BLK_WIDE_TIME) != 0].sum())
    res_start = num_blocks * (17 + (24 if has_time else 0))
    codes_start = res_start + 16 * total_p
    time_low_start = codes_start + 2 * total_code_p
    fields_size = time_low_start + (
        32 * (total_irreg_p + total_wide_p) if has_time else 0
    )

    body_end, group_step = int(body.shape[0]), 1
    if has_group_step:
        if body_end < fields_size + 8:
            raise ValueError("body truncated before group_time_step trailer")
        group_step = struct.unpack_from("<Q", body.data, body_end - 8)[0]
        if group_step < 2:
            raise ValueError(f"group_time_step must be >= 2, got {group_step}")
        body_end -= 8
    if body_end < fields_size:
        raise ValueError("decompressed body shorter than declared fields")
    _validate_metadata(block_flags, block_sizes, exponents, scales, anchors, has_time)

    # 3. Unpack & validate 2-bit sample codes and escaped float64 trailer (§4, §7).
    codes_all = _unpack_planes(body, codes_start, total_code_p, 2, np.uint8)
    block_codes: dict[int, np.ndarray] = {}
    escaped_blocks = np.zeros(num_blocks, np.bool_)
    num_escapes = code_off = 0
    for b, n_b in enumerate(block_sizes):
        if not (block_flags[b] & _BLK_SAMPLE_CODES):
            continue
        codes = codes_all[8 * code_off : 8 * code_off + n_b]
        code_off += plane_counts[b]
        esc_pos = np.flatnonzero(codes == _CODE_ESCAPE)
        rep_pos = np.flatnonzero(codes == _CODE_REPEAT_ESCAPE)
        if rep_pos.size and (not esc_pos.size or int(rep_pos[0]) < int(esc_pos[0])):
            raise ValueError(f"block {b}: repeat-escape before first escape")
        if esc_pos.size:
            num_escapes += int(esc_pos.size)
            escaped_blocks[b] = True
        block_codes[b] = codes
    if body_end - fields_size != 8 * num_escapes:
        raise ValueError("body size does not match fields and escaped_values count")
    if num_escapes:
        esc_planes = body[fields_size : fields_size + 8 * num_escapes].reshape(
            8, num_escapes
        )
        escaped = (
            np.ascontiguousarray(esc_planes.T)
            .view("<f8")
            .astype(np.float64, copy=False)
            .ravel()
        )
    else:
        escaped = np.empty(0, dtype=np.float64)

    # 4. Unpack residuals and decode values block by block (§4, §5).
    if series_byte_planes is not None and series_counts is not None:
        # Tagged group: byte-plane series first (2 byte planes of 8*P_byte), then
        # bit-plane series (16 bit planes of P_bit), each in stored series order.
        series_p_bounds: list[tuple[int, int]] = []
        b_cur = p_cur = p_byte = p_bit = 0
        for count_i, is_byte in zip(
            series_counts.tolist(), series_byte_planes, strict=True
        ):
            p_s = sum(plane_counts[b_cur : b_cur + count_i])
            series_p_bounds.append((p_cur, p_cur + p_s))
            if is_byte:
                p_byte += p_s
            else:
                p_bit += p_s
            b_cur += count_i
            p_cur += p_s
        if p_byte:
            lo_b = body[res_start : res_start + 8 * p_byte].astype(np.uint16)
            hi_b = body[res_start + 8 * p_byte : res_start + 16 * p_byte].astype(
                np.uint16
            )
            u_byte = lo_b | (hi_b << np.uint16(8))
        else:
            u_byte = np.empty(0, dtype=np.uint16)
        u_bit = _unpack_planes(body, res_start + 16 * p_byte, p_bit, 16, np.uint16)
        u_all = np.empty(8 * total_p, dtype=np.uint16)
        at_byte = at_bit = 0
        for (a, b_end), is_byte in zip(
            series_p_bounds, series_byte_planes, strict=True
        ):
            n_u = 8 * (b_end - a)
            if is_byte:
                u_all[8 * a : 8 * b_end] = u_byte[at_byte : at_byte + n_u]
                at_byte += n_u
            else:
                u_all[8 * a : 8 * b_end] = u_bit[at_bit : at_bit + n_u]
                at_bit += n_u
    elif byte_planes:
        lo_all = body[res_start : res_start + 8 * total_p].astype(np.uint16)
        hi_all = body[res_start + 8 * total_p : res_start + 16 * total_p].astype(
            np.uint16
        )
        u_all = lo_all | (hi_all << np.uint16(8))
    else:
        u_all = _unpack_planes(body, res_start, total_p, 16, np.uint16)

    values = np.empty(num_samples, dtype=np.float64)
    escaped_samples = np.zeros(num_samples, np.bool_)
    p_off = esc_idx = sample_off = 0
    for b, n_b in enumerate(block_sizes):
        if n_b == 0:
            continue
        p_b, flags = plane_counts[b], block_flags[b]
        u = u_all[8 * p_off : 8 * p_off + n_b]
        p_off += p_b

        block_vals = _decode_block_values(u, flags, exponents[b], scales[b], anchors[b])
        if b in block_codes:
            codes = block_codes[b]
            nan_mask = codes == _CODE_NAN
            if nan_mask.any():
                block_vals[nan_mask] = math.nan
            esc_pos_all = np.flatnonzero(codes >= _CODE_ESCAPE)
            if esc_pos_all.size:
                is_new = codes[esc_pos_all] == _CODE_ESCAPE
                n_new = int(np.count_nonzero(is_new))
                block_esc = escaped[esc_idx : esc_idx + n_new]
                esc_idx += n_new
                block_vals[esc_pos_all] = block_esc[np.cumsum(is_new) - 1]
                escaped_samples[sample_off + esc_pos_all] = True
        values[sample_off : sample_off + n_b] = block_vals
        sample_off += n_b

    # 5. Decode timestamps if present (§6).
    ticks_arr: np.ndarray | None = None
    if has_time:
        ticks_arr = _decode_times(
            body,
            num_blocks,
            num_samples,
            block_flags,
            block_sizes,
            time_low_start,
            total_irreg_p,
            total_wide_p,
            group_step,
            chain_restarts,
        )

    offsets_arr = np.zeros(num_blocks + 1, dtype=np.int64)
    if num_blocks:
        np.cumsum(sizes_arr, out=offsets_arr[1:])

    return DecodedWithMetadata(
        unit=time_unit,
        sizes=sizes_arr,
        offsets=offsets_arr,
        flags=flags_arr.astype(np.int64),
        exponents=exp_arr,
        scales=scales_arr,
        values=values,
        ticks=ticks_arr,
        escaped=escaped_blocks,
        escaped_samples=escaped_samples,
        tags=tags,
        series_block_counts=series_counts,
    )


def decode_group(payload: bytes) -> DecodedGroup:
    """Decodes a self-describing signewton.codec block group into a ``DecodedGroup``."""
    decoded = decode_detailed(payload)
    times = (
        None
        if decoded.ticks is None
        else decoded.ticks.view(f"datetime64[{_TIME_UNITS[decoded.unit]}]")
    )
    return DecodedGroup(
        values=decoded.values,
        times=times,
        block_sizes=decoded.sizes,
        tags=decoded.tags,
        series_block_counts=decoded.series_block_counts,
    )
