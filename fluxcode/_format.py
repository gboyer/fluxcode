# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Garry Boyer
"""Wire-format constants, header parsing, and parameter-scaling helpers."""

import enum
import math
import struct
from typing import NamedTuple

# Per-block flag bits (stored in the block_flags column).
BLOCK_FLAG_ORDER: int = 0x03
"""Block flag mask: predictor difference order (bits 0-1, values 0..3)."""

BLOCK_FLAG_DECIMAL: int = 0x04
"""Block flag bit 2: decimal quantization (base 10 instead of base 2)."""

BLOCK_FLAG_SAMPLE_CODES: int = 0x08
"""Block flag bit 3: 2-bit sample code planes present for NaN and/or escaped samples."""

BLOCK_FLAG_IRREGULAR_TIME: int = 0x10
"""Block flag bit 4: irregular timestamps with time residual planes (time axis only)."""

BLOCK_FLAG_WIDE_TIME: int = 0x20
"""Block flag bit 5: wide time residuals in 64 bit planes instead of 32 (requires bit
4).
"""

BLOCK_FLAG_SCALED: int = 0x40
"""Block flag bit 6: scaled grid with step ``(N / D) * 2^e`` (or ``10^p`` with bit 2).
"""

BLOCK_FLAG_RESERVED: int = 0x80
"""Block flag bit 7: reserved; decoders reject any block with this bit set."""

# Group header flag bits (stored in byte 1 of the 8-byte group header).
GROUP_FLAG_BYTE_PLANES: int = 0x01
"""Header flag bit 0: residual field is stored as 2 byte planes instead of 16 bit
planes.
"""

GROUP_FLAG_TIME_UNIT_SHIFT: int = 1
"""Bit position of the 3-bit time unit code in header flags (bits 1-3)."""

GROUP_FLAG_TIME_UNIT_MASK: int = 0x0E
"""Bit mask for the time unit code in header flags (bits 1-3)."""

GROUP_FLAG_GROUP_TIME_STEP: int = 0x10
"""Header flag bit 4: time_starts increases and time_steps are divided by a uint64
``group_time_step >= 2`` trailer appended in the last 8 bytes of the body.
"""

GROUP_FLAG_SERIES: int = 0x20
"""Header flag bit 5: a tagged group; the header adds uint16 ``num_series`` (>= 1) and
the body starts with the series table.
"""

GROUP_FLAG_RESERVED: int = 0xC0
"""Header flag bits 6-7: reserved; decoders reject any group with these bits set."""

GROUP_TIME_STEP_BYTES: int = 8
"""Byte length of the optional uint64 ``group_time_step`` trailer."""

MAX_BLOCK_LEN: int = 0xFFFF
"""Maximum samples per block (``block_sizes`` is uint16)."""

MAX_BLOCKS: int = 0xFFFF
"""Maximum blocks per group (header ``num_blocks`` is uint16)."""

MAX_TAG_BYTES: int = 255
"""Maximum UTF-8 byte length of one series tag."""

MAX_SERIES: int = 0xFFFF
"""Maximum series in one tagged block group (header ``num_series`` is uint16)."""

SHORT_BLOCK_LEN: int = 8
"""Blocks with at most this many samples skip statistical analysis and use order 0 at
``max_quantize_bits`` (on a decimal grid if detected).
"""

SAMPLES_PER_PLANE_BYTE: int = 8
"""Number of samples packed into each byte of a bit plane."""

# Two-bit sample exception codes.
CODE_ON_GRID: int = 0
"""Two-bit sample code (00b): sample is quantized on the block's grid."""

CODE_NAN: int = 1
"""Two-bit sample code (01b): canonical quiet NaN."""

CODE_ESCAPE: int = 2
"""Two-bit sample code (10b): escaped float64 value (±inf or outlier) from the trailer.
"""

CODE_REPEAT_ESCAPE: int = 3
"""Two-bit sample code (11b): repeat of the block's previous escaped float64 value."""

BYTES_PER_ESCAPED_VALUE: int = 8
"""Bytes per escaped sample (float64, stored byte-planed in the body trailer)."""


class TimeUnitCode(enum.IntEnum):
    """Time unit codes stored in group header flags bits 1-3 (0 means no time axis)."""

    NONE = 0
    SECONDS = 1
    MILLISECONDS = 2
    MICROSECONDS = 3
    NANOSECONDS = 4


TIME_UNIT_NAMES: dict[int, str] = {
    TimeUnitCode.SECONDS: "s",
    TimeUnitCode.MILLISECONDS: "ms",
    TimeUnitCode.MICROSECONDS: "us",
    TimeUnitCode.NANOSECONDS: "ns",
}
"""Mapping from ``TimeUnitCode`` to NumPy ``datetime64`` unit string."""

TIME_UNIT_CODES: dict[str, int] = {name: code for code, name in TIME_UNIT_NAMES.items()}
"""Mapping from NumPy ``datetime64`` unit string to ``TimeUnitCode``."""

INT64_MAX: int = 0x7FFFFFFFFFFFFFFF
"""Largest valid int64 timestamp tick."""

INT64_MIN: int = -0x8000000000000000
"""Smallest int64 value, reserved by NumPy datetime64 as NaT (never a valid tick)."""

# Valid exponent and scale bounds for quantization grids.
E_MIN: int = -1074
"""Minimum valid power-of-two exponent (step of the smallest IEEE-754 subnormal double).
"""

E_MAX: int = 1023
"""Maximum valid power-of-two exponent."""

P_MIN: int = -22
"""Minimum valid decimal exponent (10^-22 is an exact IEEE-754 double)."""

P_MAX: int = 22
"""Maximum valid decimal exponent (10^22 is an exact IEEE-754 double)."""

SCALED_E_MIN: int = -1022
"""Minimum power-of-two exponent for a scaled grid."""

SCALED_E_MAX: int = 970
"""Maximum power-of-two exponent for a scaled grid."""

SCALED_P_MAX: int = 0
"""Maximum decimal exponent for a scaled grid."""

SCALE_SHIFT: int = 16
"""Bit shift of denominator ``D`` inside packed uint32 ``grid_scales``."""

SCALE_MASK: int = 0xFFFF
"""16-bit mask for numerator ``N`` and denominator ``D`` in ``grid_scales``."""

INDEX_LIMIT: int = 1 << 52
"""Exclusive magnitude bound on decimal/scaled anchor index ``K0``."""

EXACT_INT_LIMIT: int = 1 << 53
"""Upper bound on integers representable exactly in IEEE-754 float64."""

# Grid capability levels passed to the Rust encoder.
GRIDS_BINARY: int = 0
GRIDS_DECIMAL: int = 1
GRIDS_RATIONAL: int = 2

GRIDS_LEVELS: dict[str, int] = {
    "binary": GRIDS_BINARY,
    "decimal": GRIDS_DECIMAL,
    "rational": GRIDS_RATIONAL,
}
"""Mapping from ``Params.grids`` string names to ordered grid-capability levels."""

NO_FLOOR_EXP: int = E_MIN - 64
"""Sentinel exponent representing an inactive noise or tolerance floor."""


def tolerance_exponent(abs_tol: float) -> int:
    """Computes the coarsest power-of-two exponent whose half-step does not exceed
    ``abs_tol``.
    """
    if not abs_tol > 0:
        return NO_FLOOR_EXP
    return min(math.floor(math.log2(abs_tol)) + 1, E_MAX)


def tolerance_step(abs_tol: float) -> float:
    """Computes the maximum step ``2 * abs_tol`` allowed by an absolute error bound."""
    if not abs_tol > 0:
        return 0.0
    step = 2.0 * float(abs_tol)
    return step if math.isfinite(step) else 0.0


# Header constants and parser.
FORMAT_VERSION: int = 1
"""Wire format version stored in byte 0 of the group header."""

GROUP_HEADER = struct.Struct("<BBHI")
"""Struct layout for the 8-byte little-endian group header (version, flags, num_blocks,
num_samples).
"""

HEADER_BYTES: int = GROUP_HEADER.size
"""Size of the group header in bytes (8)."""

MAX_GROUP_SAMPLES: int = 1 << 26
"""Maximum sample count accepted by decoders before decompressing a zstd frame."""


class GroupHeader(NamedTuple):
    """Parsed fields of a block group header (8 bytes untagged, 10 bytes tagged)."""

    num_blocks: int
    num_samples: int
    byte_planes: bool
    time_unit: int
    group_time_step: bool = False
    num_series: int = 0


def pack_header(
    num_blocks: int,
    num_samples: int,
    byte_planes: bool,
    time_unit: int,
    group_time_step: bool = False,
) -> bytes:
    """Encodes the 8-byte block group header."""
    flags = (
        (GROUP_FLAG_BYTE_PLANES if byte_planes else 0)
        | (time_unit << GROUP_FLAG_TIME_UNIT_SHIFT)
        | (GROUP_FLAG_GROUP_TIME_STEP if group_time_step else 0)
    )
    return GROUP_HEADER.pack(FORMAT_VERSION, flags, num_blocks, num_samples)


def unpack_header(group: bytes) -> GroupHeader:
    """Parses and validates the 8-byte header of a compressed block group."""
    if len(group) < HEADER_BYTES:
        raise ValueError(
            f"block group of {len(group)} bytes is shorter than its "
            f"{HEADER_BYTES}-byte header"
        )
    version, flags, num_blocks, num_samples = GROUP_HEADER.unpack_from(group)
    if version != FORMAT_VERSION:
        raise ValueError(
            f"block group format version {version} is not supported "
            f"(expected {FORMAT_VERSION})"
        )
    if flags & GROUP_FLAG_RESERVED:
        raise ValueError(
            "block group header sets reserved bits (not supported by this version)"
        )
    time_unit = (flags & GROUP_FLAG_TIME_UNIT_MASK) >> GROUP_FLAG_TIME_UNIT_SHIFT
    if time_unit > TimeUnitCode.NANOSECONDS:
        raise ValueError(
            f"block group header time unit {time_unit} is not supported "
            f"(expected 0 to {int(TimeUnitCode.NANOSECONDS)})"
        )
    if num_samples > min(MAX_GROUP_SAMPLES, num_blocks * MAX_BLOCK_LEN):
        raise ValueError(
            f"block group sample count {num_samples} is over {MAX_GROUP_SAMPLES} "
            f"or what {num_blocks} blocks can hold"
        )
    has_group_time_step = bool(flags & GROUP_FLAG_GROUP_TIME_STEP)
    if has_group_time_step and not time_unit:
        raise ValueError("block group header sets group_time_step without a time axis")
    num_series = 0
    if flags & GROUP_FLAG_SERIES:
        if flags & GROUP_FLAG_BYTE_PLANES:
            raise ValueError(
                "tagged block group header must not set byte_planes "
                "(layouts live in series table)"
            )
        if len(group) < HEADER_BYTES + 2:
            raise ValueError("tagged block group is shorter than its 10-byte header")
        num_series = int.from_bytes(group[HEADER_BYTES : HEADER_BYTES + 2], "little")
        if not num_series:
            raise ValueError("tagged block group header has no series")
    return GroupHeader(
        num_blocks,
        num_samples,
        bool(flags & GROUP_FLAG_BYTE_PLANES),
        time_unit,
        has_group_time_step,
        num_series,
    )
