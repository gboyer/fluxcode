# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Garry Boyer
"""Helpers for tests and benchmarks: pure-Python wire-format reader/writer, layout
repacking, and multi-group series helpers.
"""

from __future__ import annotations

import math
from contextlib import contextmanager
from typing import NamedTuple

import numpy as np
import zstandard

import fluxcode
from fluxcode import Params, _args, _compress, _format, _group

BLOCK_LEN = 1000
PER_GROUP = 60  # the helpers assume 60 blocks of 1000 samples per group

_DCTX = zstandard.ZstdDecompressor()
_CCTX = zstandard.ZstdCompressor(level=3, write_checksum=False, write_content_size=True)


class EncodedTimeColumns(NamedTuple):
    starts: np.ndarray
    steps: np.ndarray
    refs: np.ndarray
    residuals: np.ndarray


class EncodedBlockColumns(NamedTuple):
    block_flags: np.ndarray
    block_sizes: np.ndarray
    grid_exponents: np.ndarray
    grid_scales: np.ndarray
    block_anchors: np.ndarray
    residuals: np.ndarray
    sample_codes: np.ndarray
    time_columns: EncodedTimeColumns | None
    escaped_values: np.ndarray = np.zeros(0, np.float64)


class BodyLayout(NamedTuple):
    sample_offsets: np.ndarray
    plane_byte_offsets: np.ndarray
    code_plane_offsets: np.ndarray
    time_low_offsets: np.ndarray
    time_high_offsets: np.ndarray


def compute_body_layout(block_flags: np.ndarray, block_sizes: np.ndarray) -> BodyLayout:
    sizes = np.asarray(block_sizes, dtype=np.int64)
    flags = np.asarray(block_flags, dtype=np.uint8)
    plane_bytes = (sizes + 7) // 8
    sample_offsets = np.concatenate([[0], np.cumsum(sizes)])
    plane_byte_offsets = np.concatenate([[0], np.cumsum(plane_bytes)])
    code_bytes = np.where(
        (flags & _format.BLOCK_FLAG_SAMPLE_CODES) != 0, plane_bytes, 0
    )
    low_bytes = np.where(
        (flags & _format.BLOCK_FLAG_IRREGULAR_TIME) != 0, plane_bytes, 0
    )
    high_bytes = np.where((flags & _format.BLOCK_FLAG_WIDE_TIME) != 0, plane_bytes, 0)
    return BodyLayout(
        sample_offsets,
        plane_byte_offsets,
        np.concatenate([[0], np.cumsum(code_bytes)]),
        np.concatenate([[0], np.cumsum(low_bytes)]),
        np.concatenate([[0], np.cumsum(high_bytes)]),
    )


def body_byte_size(num_blocks: int, offsets: BodyLayout, has_time: bool) -> int:
    size = num_blocks * (17 + (24 if has_time else 0))
    size += int(offsets.plane_byte_offsets[-1]) * 16
    size += int(offsets.code_plane_offsets[-1]) * 2
    if has_time:
        size += (
            int(offsets.time_low_offsets[-1]) + int(offsets.time_high_offsets[-1])
        ) * 32
    return size


def _read_col_u64(body: np.ndarray, start: int, count: int, width: int) -> np.ndarray:
    out = np.zeros(count, dtype=np.uint64)
    for k in range(width):
        out |= body[start + k * count : start + (k + 1) * count].astype(np.uint64) << (
            8 * k
        )
    return out


def _write_col_u64(
    body: np.ndarray, start: int, values: np.ndarray, width: int
) -> None:
    count = values.shape[0]
    u = values.astype(np.uint64, copy=False)
    for k in range(width):
        body[start + k * count : start + (k + 1) * count] = (u >> (8 * k)) & 0xFF


def decompress_body(group: bytes) -> tuple[_format.GroupHeader, np.ndarray]:
    """Decompresses ``group`` and unscales any ``group_time_step`` trailer."""
    header = _format.unpack_header(group)
    body = np.frombuffer(
        _DCTX.decompress(group[_format.HEADER_BYTES :]), dtype=np.uint8
    ).copy()
    if header.group_time_step:
        step = int(body[-8:].view(np.uint64)[0])
        body = body[:-8].copy()
        nb = header.num_blocks
        sizes = _read_col_u64(body, nb, nb, 2)
        raw_starts = _read_col_u64(body, 17 * nb, nb, 8)
        raw_steps = _read_col_u64(body, 25 * nb, nb, 8)
        seen = False
        for b in range(nb):
            if sizes[b] == 0:
                continue
            if seen:
                raw_starts[b] = np.uint64(int(raw_starts[b]) * step)
            seen = True
            raw_steps[b] = np.uint64(int(raw_steps[b]) * step)
        _write_col_u64(body, 17 * nb, raw_starts, 8)
        _write_col_u64(body, 25 * nb, raw_steps, 8)
        header = header._replace(group_time_step=False)
    return header, body


def group_rows(group: bytes) -> EncodedBlockColumns:
    """Deserializes a compressed block group into its wire-format columns."""
    header, body = decompress_body(group)
    nb = header.num_blocks
    has_time = header.time_unit != 0
    block_flags = body[:nb].copy()
    block_sizes = _read_col_u64(body, nb, nb, 2).astype(np.int64)
    exp_u = _read_col_u64(body, 3 * nb, nb, 2).astype(np.int64)
    grid_exponents = exp_u - ((exp_u & 0x8000) << 1)
    grid_scales = _read_col_u64(body, 5 * nb, nb, 4).astype(np.int64)
    block_anchors = _read_col_u64(body, 9 * nb, nb, 8).view(np.int64)

    lay = compute_body_layout(block_flags, block_sizes)
    num_samples = int(lay.sample_offsets[-1])
    total_p = int(lay.plane_byte_offsets[-1])
    total_code_p = int(lay.code_plane_offsets[-1])
    total_low_p = int(lay.time_low_offsets[-1])
    total_high_p = int(lay.time_high_offsets[-1])

    res_start = nb * (17 + (24 if has_time else 0))
    codes_start = res_start + 16 * total_p
    time_low_start = codes_start + 2 * total_code_p
    fields_size = time_low_start + (
        32 * (total_low_p + total_high_p) if has_time else 0
    )

    # Residuals
    residuals = np.empty(num_samples, dtype=np.int16)
    if total_p:
        if header.byte_planes:
            bp = body[res_start : res_start + 16 * total_p].reshape(2, 8 * total_p)
            for b in range(nb):
                s0, s1 = int(lay.sample_offsets[b]), int(lay.sample_offsets[b + 1])
                if s0 == s1:
                    continue
                p0 = 8 * int(lay.plane_byte_offsets[b])
                u = bp[0, p0 : p0 + (s1 - s0)].astype(np.uint16) | (
                    bp[1, p0 : p0 + (s1 - s0)].astype(np.uint16) << 8
                )
                v = ((u >> 1) ^ (-(u & 1))).astype(np.int16)
                residuals[s0:s1] = v
        else:
            planes = body[res_start : res_start + 16 * total_p].reshape(16, total_p)
            for b in range(nb):
                s0, s1 = int(lay.sample_offsets[b]), int(lay.sample_offsets[b + 1])
                if s0 == s1:
                    continue
                p0, p1 = (
                    int(lay.plane_byte_offsets[b]),
                    int(lay.plane_byte_offsets[b + 1]),
                )
                n_b = s1 - s0
                bits = np.unpackbits(planes[:, p0:p1], axis=1, bitorder="little")[
                    :, :n_b
                ]
                u = np.zeros(n_b, dtype=np.uint16)
                for j in range(16):
                    u |= bits[j].astype(np.uint16) << j
                residuals[s0:s1] = ((u >> 1) ^ (-(u & 1))).astype(np.int16)

    # Sample codes
    sample_codes = np.zeros(num_samples, dtype=np.uint8)
    if total_code_p:
        cplanes = body[codes_start : codes_start + 2 * total_code_p].reshape(
            2, total_code_p
        )
        for b in range(nb):
            if not (block_flags[b] & _format.BLOCK_FLAG_SAMPLE_CODES):
                continue
            s0, s1 = int(lay.sample_offsets[b]), int(lay.sample_offsets[b + 1])
            c0, c1 = int(lay.code_plane_offsets[b]), int(lay.code_plane_offsets[b + 1])
            n_b = s1 - s0
            b0 = np.unpackbits(cplanes[0, c0:c1], bitorder="little")[:n_b]
            b1 = np.unpackbits(cplanes[1, c0:c1], bitorder="little")[:n_b]
            sample_codes[s0:s1] = b0 | (b1 << 1)

    # Time columns
    time_columns: EncodedTimeColumns | None = None
    if has_time:
        raw_starts = _read_col_u64(body, 17 * nb, nb, 8)
        starts = np.zeros(nb, dtype=np.int64)
        seen = False
        prev = 0
        for b in range(nb):
            if block_sizes[b] == 0:
                continue
            if not seen:
                cur = int(raw_starts[b].view(np.int64))
            else:
                cur = prev + int(raw_starts[b])
            starts[b] = cur
            prev = cur
            seen = True
        steps = _read_col_u64(body, 25 * nb, nb, 8).view(np.int64)
        refs = _read_col_u64(body, 33 * nb, nb, 8)
        t_res = np.zeros(num_samples, dtype=np.uint64)
        if total_low_p:
            low_p = body[time_low_start : time_low_start + 32 * total_low_p].reshape(
                32, total_low_p
            )
            high_start = time_low_start + 32 * total_low_p
            high_p = (
                body[high_start : high_start + 32 * total_high_p].reshape(
                    32, total_high_p
                )
                if total_high_p
                else None
            )
            for b in range(nb):
                if not (block_flags[b] & _format.BLOCK_FLAG_IRREGULAR_TIME):
                    continue
                s0, s1 = int(lay.sample_offsets[b]), int(lay.sample_offsets[b + 1])
                n_b = s1 - s0
                l0, l1 = int(lay.time_low_offsets[b]), int(lay.time_low_offsets[b + 1])
                bits = np.unpackbits(low_p[:, l0:l1], axis=1, bitorder="little")[
                    :, :n_b
                ]
                val = np.zeros(n_b, dtype=np.uint64)
                for j in range(32):
                    val |= bits[j].astype(np.uint64) << np.uint64(j)
                if (
                    block_flags[b] & _format.BLOCK_FLAG_WIDE_TIME
                ) and high_p is not None:
                    h0, h1 = (
                        int(lay.time_high_offsets[b]),
                        int(lay.time_high_offsets[b + 1]),
                    )
                    hbits = np.unpackbits(high_p[:, h0:h1], axis=1, bitorder="little")[
                        :, :n_b
                    ]
                    for j in range(32):
                        val |= hbits[j].astype(np.uint64) << np.uint64(32 + j)
                t_res[s0:s1] = val
        time_columns = EncodedTimeColumns(starts, steps, refs, t_res)

    # Escaped values
    num_escapes = (body.shape[0] - fields_size) // 8
    if num_escapes:
        esc_u = _read_col_u64(body, fields_size, num_escapes, 8)
        escaped_values = esc_u.view(np.float64)
    else:
        escaped_values = np.zeros(0, dtype=np.float64)

    return EncodedBlockColumns(
        block_flags,
        block_sizes,
        grid_exponents,
        grid_scales,
        block_anchors,
        residuals,
        sample_codes,
        time_columns,
        escaped_values,
    )


def write_body(
    block_flags: np.ndarray,
    block_sizes: np.ndarray,
    grid_exponents: np.ndarray,
    grid_scales: np.ndarray,
    block_anchors: np.ndarray,
    residuals: np.ndarray,
    sample_codes: np.ndarray | None = None,
    byte_planes: bool = False,
    time_columns: EncodedTimeColumns | None = None,
    escaped_values: np.ndarray | None = None,
) -> np.ndarray:
    """Serializes wire-format columns into an uncompressed uint8 body."""
    flags = np.asarray(block_flags, dtype=np.uint8)
    sizes = np.asarray(block_sizes, dtype=np.int64)
    nb = flags.shape[0]
    has_time = time_columns is not None
    lay = compute_body_layout(flags, sizes)
    fields_size = body_byte_size(nb, lay, has_time)
    esc = (
        np.zeros(0, dtype=np.float64)
        if escaped_values is None
        else np.asarray(escaped_values, dtype=np.float64)
    )
    body = np.zeros(fields_size + 8 * esc.shape[0], dtype=np.uint8)
    body[:nb] = flags
    _write_col_u64(body, nb, sizes.astype(np.uint64), 2)
    _write_col_u64(
        body, 3 * nb, np.asarray(grid_exponents, dtype=np.int16).view(np.uint16), 2
    )
    _write_col_u64(body, 5 * nb, np.asarray(grid_scales, dtype=np.uint32), 4)
    _write_col_u64(
        body, 9 * nb, np.asarray(block_anchors, dtype=np.int64).view(np.uint64), 8
    )

    if time_columns is not None:
        raw_starts = np.zeros(nb, dtype=np.uint64)
        seen = False
        prev = 0
        for b in range(nb):
            if sizes[b] == 0:
                continue
            cur = int(time_columns.starts[b])
            if not seen:
                raw_starts[b] = np.int64(cur).view(np.uint64)
            else:
                raw_starts[b] = np.uint64((cur - prev) & 0xFFFFFFFFFFFFFFFF)
            prev = cur
            seen = True
        _write_col_u64(body, 17 * nb, raw_starts, 8)
        _write_col_u64(
            body,
            25 * nb,
            np.asarray(time_columns.steps, dtype=np.int64).view(np.uint64),
            8,
        )
        _write_col_u64(body, 33 * nb, np.asarray(time_columns.refs, dtype=np.uint64), 8)

    total_p = int(lay.plane_byte_offsets[-1])
    total_code_p = int(lay.code_plane_offsets[-1])
    total_low_p = int(lay.time_low_offsets[-1])
    total_high_p = int(lay.time_high_offsets[-1])
    res_start = nb * (17 + (24 if has_time else 0))
    codes_start = res_start + 16 * total_p
    time_low_start = codes_start + 2 * total_code_p

    if total_p:
        res_i32 = np.asarray(residuals, dtype=np.int16).astype(np.int32)
        zz = (((res_i32 << 1) ^ (res_i32 >> 15)) & 0xFFFF).astype(np.uint16)
        if byte_planes:
            bp = body[res_start : res_start + 16 * total_p].reshape(2, 8 * total_p)
            for b in range(nb):
                s0, s1 = int(lay.sample_offsets[b]), int(lay.sample_offsets[b + 1])
                if s0 == s1:
                    continue
                p0 = 8 * int(lay.plane_byte_offsets[b])
                n_b = s1 - s0
                bp[0, p0 : p0 + n_b] = (zz[s0:s1] & 0xFF).astype(np.uint8)
                bp[1, p0 : p0 + n_b] = (zz[s0:s1] >> 8).astype(np.uint8)
        else:
            planes = body[res_start : res_start + 16 * total_p].reshape(16, total_p)
            for b in range(nb):
                s0, s1 = int(lay.sample_offsets[b]), int(lay.sample_offsets[b + 1])
                if s0 == s1:
                    continue
                p0, p1 = (
                    int(lay.plane_byte_offsets[b]),
                    int(lay.plane_byte_offsets[b + 1]),
                )
                padded = np.zeros(8 * (p1 - p0), dtype=np.uint16)
                padded[: s1 - s0] = zz[s0:s1]
                for j in range(16):
                    planes[j, p0:p1] = np.packbits(
                        ((padded >> j) & 1).astype(np.uint8), bitorder="little"
                    )

    if total_code_p:
        assert sample_codes is not None
        cplanes = body[codes_start : codes_start + 2 * total_code_p].reshape(
            2, total_code_p
        )
        for b in range(nb):
            if not (flags[b] & _format.BLOCK_FLAG_SAMPLE_CODES):
                continue
            s0, s1 = int(lay.sample_offsets[b]), int(lay.sample_offsets[b + 1])
            c0, c1 = int(lay.code_plane_offsets[b]), int(lay.code_plane_offsets[b + 1])
            padded = np.zeros(8 * (c1 - c0), dtype=np.uint8)
            padded[: s1 - s0] = sample_codes[s0:s1]
            cplanes[0, c0:c1] = np.packbits(padded & 1, bitorder="little")
            cplanes[1, c0:c1] = np.packbits((padded >> 1) & 1, bitorder="little")

    if time_columns is not None and total_low_p:
        t_res = np.asarray(time_columns.residuals, dtype=np.uint64)
        low_p = body[time_low_start : time_low_start + 32 * total_low_p].reshape(
            32, total_low_p
        )
        high_start = time_low_start + 32 * total_low_p
        high_p = (
            body[high_start : high_start + 32 * total_high_p].reshape(32, total_high_p)
            if total_high_p
            else None
        )
        for b in range(nb):
            if not (flags[b] & _format.BLOCK_FLAG_IRREGULAR_TIME):
                continue
            s0, s1 = int(lay.sample_offsets[b]), int(lay.sample_offsets[b + 1])
            l0, l1 = int(lay.time_low_offsets[b]), int(lay.time_low_offsets[b + 1])
            padded = np.zeros(8 * (l1 - l0), dtype=np.uint64)
            padded[: s1 - s0] = t_res[s0:s1]
            for j in range(32):
                low_p[j, l0:l1] = np.packbits(
                    ((padded >> np.uint64(j)) & np.uint64(1)).astype(np.uint8),
                    bitorder="little",
                )
            if (flags[b] & _format.BLOCK_FLAG_WIDE_TIME) and high_p is not None:
                h0, h1 = (
                    int(lay.time_high_offsets[b]),
                    int(lay.time_high_offsets[b + 1]),
                )
                for j in range(32):
                    high_p[j, h0:h1] = np.packbits(
                        ((padded >> np.uint64(32 + j)) & np.uint64(1)).astype(np.uint8),
                        bitorder="little",
                    )

    if esc.shape[0]:
        _write_col_u64(body, fields_size, esc.view(np.uint64), 8)
    return body


def repack_layout(group: bytes, layout: str) -> bytes:
    """Repacks a compressed group into forced ``"bit"`` or ``"byte"`` residual planes."""
    want_byte = layout == "byte"
    header = _format.unpack_header(group)
    if header.byte_planes == want_byte:
        return group
    body = np.frombuffer(
        _DCTX.decompress(group[_format.HEADER_BYTES :]), dtype=np.uint8
    ).copy()
    nb = header.num_blocks
    has_time = header.time_unit != 0
    sizes = _read_col_u64(body, nb, nb, 2).astype(np.int64)
    lay = compute_body_layout(body[:nb], sizes)
    total_p = int(lay.plane_byte_offsets[-1])
    res_start = nb * (17 + (24 if has_time else 0))
    if total_p:
        region = body[res_start : res_start + 16 * total_p]
        if want_byte:
            bit_p = region.reshape(16, total_p)
            bits = np.unpackbits(bit_p, axis=1, bitorder="little")  # (16, 8*total_p)
            lo = np.zeros(8 * total_p, dtype=np.uint8)
            hi = np.zeros(8 * total_p, dtype=np.uint8)
            for j in range(8):
                lo |= bits[j] << j
                hi |= bits[8 + j] << j
            region[: 8 * total_p] = lo
            region[8 * total_p :] = hi
        else:
            lo = region[: 8 * total_p].copy()
            hi = region[8 * total_p :].copy()
            bit_p = region.reshape(16, total_p)
            for j in range(8):
                bit_p[j] = np.packbits((lo >> j) & 1, bitorder="little")
                bit_p[8 + j] = np.packbits((hi >> j) & 1, bitorder="little")
    new_hdr = _format.pack_header(
        header.num_blocks,
        header.num_samples,
        want_byte,
        header.time_unit,
        header.group_time_step,
    )
    raw = body.tobytes()
    plane_bytes = 8 * total_p if want_byte else total_p
    if plane_bytes >= _compress.FLUSH_MIN_PLANE_BYTES:
        n_planes = 2 if want_byte else 16
        cuts = [res_start]
        for j in range(n_planes):
            ps = res_start + j * plane_bytes
            pe = ps + plane_bytes
            if (
                int(np.count_nonzero(body[ps:pe])) * _compress.FLUSH_MIN_DENSITY
                > plane_bytes
            ):
                cuts.append(pe)
        cobj = _CCTX.compressobj(size=len(raw))
        parts: list[bytes] = []
        prev = 0
        for cut in cuts:
            if prev < cut < len(raw):
                parts.append(cobj.compress(raw[prev:cut]))
                parts.append(cobj.flush(zstandard.COMPRESSOBJ_FLUSH_BLOCK))
                prev = cut
        parts.append(cobj.compress(raw[prev:]))
        parts.append(cobj.flush(zstandard.COMPRESSOBJ_FLUSH_FINISH))
        return new_hdr + b"".join(parts)
    return new_hdr + _CCTX.compress(raw)


@contextmanager
def planes(layout: str):
    """Forces every block group encoded or updated inside the block to use ``"bit"`` or
    ``"byte"`` residual planes.
    """
    real = _compress._rust

    class _LayoutProxy:
        def __getattr__(self, name: str):
            return getattr(real, name)

        def encode_group(self, *args, **kwargs):
            payload, *rest = real.encode_group(*args, **kwargs)
            return (repack_layout(payload, layout), *rest)

        def update_group(self, *args, **kwargs):
            payload, *rest = real.update_group(*args, **kwargs)
            return (repack_layout(payload, layout), *rest)

        def encode_time_blocks(self, *args, **kwargs):
            payload, *rest = real.encode_time_blocks(*args, **kwargs)
            return (repack_layout(payload, layout), *rest)

        def update_time_blocks(self, *args, **kwargs):
            payload, *rest = real.update_time_blocks(*args, **kwargs)
            return (repack_layout(payload, layout), *rest)

        def replace_time_blocks(self, *args, **kwargs):
            payload, *rest = real.replace_time_blocks(*args, **kwargs)
            return (repack_layout(payload, layout), *rest)

    _compress._rust = _LayoutProxy()  # type: ignore[assignment]  # ty: ignore[invalid-assignment]
    try:
        yield
    finally:
        _compress._rust = real


def encode_series(x, params=Params(), *, effort=fluxcode.DEFAULT_EFFORT):
    encoded = fluxcode.encode(
        x, params, block_len=BLOCK_LEN, blocks_per_group=PER_GROUP, effort=effort
    )
    return encoded.payloads, encoded.block_min, encoded.block_max, encoded.block_mean


def decode_series(groups):
    """decode() of encode_series' block groups, joined back into one series."""
    return np.concatenate([decoded.values for decoded in fluxcode.decode(groups)])


def flags_params(groups):
    hp = [(group_rows(u).block_flags, group_rows(u).grid_exponents) for u in groups]
    return np.concatenate([h for h, _ in hp]), np.concatenate([p for _, p in hp])


def gated(x, f=0.25):
    """Per block: did the noise floor coarsen the step? Against the same encode without it: an exact
    coarse power-of-two grid coarsens it too (the index gcd). Decimal detection off: p isn't an
    exponent.
    """
    _, param = flags_params(
        encode_series(x, Params(noise_floor_sigma=f, grids="binary"))[0]
    )
    _, plain = flags_params(
        encode_series(x, Params(noise_floor_sigma=0, grids="binary"))[0]
    )
    return param > plain


def unchecked_params(**kw):
    """Params with values validation rejects (e.g. targets below 6), for probing the encoder."""
    p = Params()
    for k, v in kw.items():
        object.__setattr__(p, k, v)
    return p


def min_exponent_for_span(range_span: float, bits: int) -> int:
    """Finest power-of-two exponent whose step fits ``range_span`` in ``bits`` bits."""
    if range_span <= 0.0:
        return 0
    _, exp = math.frexp(range_span)
    e = exp - bits
    if math.ldexp(range_span, -e) >= (1 << bits) - 0.5:
        e += 1
    return max(e, _format.E_MIN)


def snapped_exponent_for_range(lo: float, hi: float, bits: int) -> int:
    """Finest power-of-two exponent whose snapped grid covers ``[lo, hi]`` in ``bits`` bits."""
    if hi <= lo:
        return 0
    span = hi - lo
    e = min_exponent_for_span(span, bits) - (1 if bits < 16 else 0)
    limit = (1 << bits) if bits < 16 else (1 << 16) - 1
    while e < _format.E_MAX:
        step = math.ldexp(1.0, e)
        if float(np.rint(hi / step)) - float(np.rint(lo / step)) <= limit:
            return e
        e += 1
    return _format.E_MAX


def encode_unchecked(x, **kw):
    """encode_group's bytes for one block group under unchecked_params(**kw)."""
    x = np.asarray(x, np.float64)
    return _group.encode(
        x, _args.fixed_sizes(x.shape[0], BLOCK_LEN), unchecked_params(**kw)
    ).payload
