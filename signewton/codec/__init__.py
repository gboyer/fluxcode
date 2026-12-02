# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Garry Boyer
"""Bounded-error compression of float64 time series with exact grid detection.

Provides bounded-error lossy compression for 1D float64 arrays, while automatically
detecting and preserving values that lie on exact binary, decimal, or rational-step
grids (such as 0.01, 0.05, thirds, or ADC / calibration steps). Data is organized into
self-describing block groups of blocks, each block holding 0 to 65,535 samples: a block
group decodes on its own. Encoding also returns per-block summary statistics (minimum,
maximum, mean of finite samples, and block start timestamps when timed) for the caller
to store if useful.

Typical usage:

    import signewton.codec

    # Encode a dense series into a single block group, in blocks of 1000 samples:
    encoded = signewton.codec.encode_group(x, block_len=1000)

    # Decode the block group (within the error bound, exact on detected grids):
    decoded = signewton.codec.decode_group(encoded.payload)

    # With timestamps (datetime64, or integer ticks with time_unit), stored exactly
    # (or within Params(time_error=...) of an interval):
    encoded = signewton.codec.encode_group(x, block_len=1000, times=t)
    decoded = signewton.codec.decode_group(encoded.payload)

    # Explicit blocks of any size (a flat array and each block's size):
    encoded = signewton.codec.encode_blocks(x, block_sizes=[1000, 998, 0, 1003])

    # Pack multiple tagged series into one block group and access lazily by tag:
    tagged = signewton.codec.encode_tagged(
        {
            "TI-101": signewton.codec.SeriesInput(x1, t1),
            "PI-202": signewton.codec.SeriesInput(x2, t2, absolute_tolerance=0.05),
        },
    )
    series_map = signewton.codec.decode_group(tagged.payload).series()

    # Replace block 3 and append a block:
    updated = signewton.codec.update(encoded.payload, {3: block3, 4: block4})

    # Upsert new samples and/or delete time ranges in a timed group (carrying untouched
    # blocks over losslessly without re-quantizing):
    ranges = signewton.codec.contiguous_ranges(t_new)
    updated = signewton.codec.upsert(
        encoded.payload, x_new, t_new, delete_ranges=ranges
    )
"""

from ._api import (
    concat,
    decode,
    decode_group,
    encode,
    encode_blocks,
    encode_group,
    encode_tagged,
    split_tagged,
    update,
    upsert,
)
from ._sizing import (
    DEFAULT_PREFERRED_DURATIONS,
    DEFAULT_TIME_BLOCK_SIZING,
    TimeBlockSizing,
    contiguous_ranges,
    time_block_sizes,
)
from ._types import (
    DEFAULT_EFFORT,
    DEFAULT_NOISE_FLOOR_SIGMA,
    DecodedGroup,
    EncodedGroup,
    EncodedSeries,
    Params,
    SeriesInput,
    TimeUnit,
    UpdatedGroup,
)

__all__ = [
    "DEFAULT_EFFORT",
    "DEFAULT_NOISE_FLOOR_SIGMA",
    "DEFAULT_PREFERRED_DURATIONS",
    "DEFAULT_TIME_BLOCK_SIZING",
    "DecodedGroup",
    "EncodedGroup",
    "EncodedSeries",
    "Params",
    "SeriesInput",
    "TimeBlockSizing",
    "TimeUnit",
    "UpdatedGroup",
    "concat",
    "contiguous_ranges",
    "decode",
    "decode_group",
    "encode",
    "encode_blocks",
    "encode_group",
    "encode_tagged",
    "split_tagged",
    "time_block_sizes",
    "update",
    "upsert",
]

__version__: str = "0.1.0"
"""Package version string."""
