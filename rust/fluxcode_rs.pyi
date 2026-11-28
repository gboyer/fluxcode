# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Garry Boyer
"""Type stubs for the optional ``fluxcode_rs`` Rust accelerator extension."""

from collections.abc import Sequence
from typing import Literal

import numpy as np
import numpy.typing as npt

INTERFACE_VERSION: int
FLUSH_MIN_DENSITY: int
FLUSH_MIN_PLANE_BYTES: int
SERIES_FLUSH_MIN_BYTES: int
BYTE_PLANES_BIT: int
BYTE_PLANES_MAX_SHARE: float

def compress_group(
    block_flags: npt.NDArray[np.uint8],
    block_sizes: npt.NDArray[np.int64],
    grid_exponents: npt.NDArray[np.int64],
    grid_scales: npt.NDArray[np.int64],
    block_anchors: npt.NDArray[np.int64],
    residuals: npt.NDArray[np.int16],
    sample_codes: npt.NDArray[np.uint8],
    escaped_values: npt.NDArray[np.float64],
    layout: str,
    flush: bool,
    zstd_levels: Sequence[int],
) -> bytes: ...
def pack_group(
    body: npt.NDArray[np.uint8],
    num_blocks: int,
    num_samples: int,
    num_plane_bytes: int,
    time_unit: int,
    layout: str,
    flush: bool,
    zstd_levels: Sequence[int],
    group_time_step: bool = False,
) -> bytes: ...
def decode_group(
    payload: bytes,
) -> tuple[
    npt.NDArray[np.float64],
    npt.NDArray[np.int64] | None,
    int,
    npt.NDArray[np.int64],
    tuple[list[str], npt.NDArray[np.int64]] | None,
]: ...
def encode_value_columns(
    samples: npt.NDArray[np.float64],
    block_sizes: npt.NDArray[np.int64],
    ticks: npt.NDArray[np.int64],
    time_flags: npt.NDArray[np.uint8],
    min_bits: int,
    max_bits: int,
    orders_mask: int,
    noise_factor: float,
    target_bits: float,
    grids: int,
    tolerance_exp: int,
    tol_step: float,
) -> tuple[
    npt.NDArray[np.uint8],
    npt.NDArray[np.int64],
    npt.NDArray[np.int64],
    npt.NDArray[np.int64],
    npt.NDArray[np.int16],
    npt.NDArray[np.uint8],
    npt.NDArray[np.float64],
    npt.NDArray[np.float64],
    npt.NDArray[np.float64],
    npt.NDArray[np.float64],
]: ...
def encode_untimed_group(
    samples: npt.NDArray[np.float64],
    block_sizes: npt.NDArray[np.int64],
    min_bits: int,
    max_bits: int,
    orders_mask: int,
    noise_factor: float,
    target_bits: float,
    grids: int,
    tolerance_exp: int,
    tol_step: float,
    layout: str,
    flush: bool,
    zstd_levels: Sequence[int],
) -> tuple[
    bytes,
    npt.NDArray[np.float64],
    npt.NDArray[np.float64],
    npt.NDArray[np.float64],
]: ...
def encode_group(
    samples: npt.NDArray[np.float64],
    block_sizes: npt.NDArray[np.int64],
    ticks: npt.NDArray[np.int64] | None,
    time_unit: int,
    time_error: float,
    snap: bool,
    min_bits: int,
    max_bits: int,
    orders_mask: int,
    noise_factor: float,
    target_bits: float,
    grids: int,
    tolerance_exp: int,
    tol_step: float,
    layout: str,
    flush: bool,
    zstd_levels: Sequence[int],
    tag: str | None = None,
) -> tuple[
    bytes,
    npt.NDArray[np.float64],
    npt.NDArray[np.float64],
    npt.NDArray[np.float64],
    npt.NDArray[np.int64] | None,
]: ...
def encode_tagged_group(
    tags: list[str],
    samples: npt.NDArray[np.float64],
    block_sizes: npt.NDArray[np.int64],
    series_block_counts: npt.NDArray[np.int64],
    ticks: npt.NDArray[np.int64] | None,
    time_unit: int,
    time_error: float,
    min_bits: int,
    max_bits: int,
    orders_mask: int,
    noise_factor: float,
    target_bits: float,
    grids: int,
    tolerance_exp: int,
    tol_step: float,
    layout: str,
    flush: bool,
    zstd_levels: Sequence[int],
    order: str,
) -> tuple[
    tuple[
        bytes,
        npt.NDArray[np.float64],
        npt.NDArray[np.float64],
        npt.NDArray[np.float64],
        npt.NDArray[np.int64] | None,
    ],
    npt.NDArray[np.int64],
]: ...
def update_group(
    payload: bytes,
    indices: npt.NDArray[np.int64],
    samples: npt.NDArray[np.float64],
    block_sizes: npt.NDArray[np.int64],
    ticks: npt.NDArray[np.int64] | None,
    time_error: float,
    min_bits: int,
    max_bits: int,
    orders_mask: int,
    noise_factor: float,
    target_bits: float,
    grids: int,
    tolerance_exp: int,
    tol_step: float,
    layout: str,
    flush: bool,
    zstd_levels: Sequence[int],
) -> tuple[
    bytes,
    npt.NDArray[np.int64],
    npt.NDArray[np.float64],
    npt.NDArray[np.float64],
    npt.NDArray[np.float64],
    npt.NDArray[np.int64] | None,
]: ...
def encode_time_blocks(
    samples: npt.NDArray[np.float64],
    ticks: npt.NDArray[np.int64],
    start_time: int,
    block_duration: int,
    time_unit: int,
    time_error: float,
    min_bits: int,
    max_bits: int,
    orders_mask: int,
    noise_factor: float,
    target_bits: float,
    grids: int,
    tolerance_exp: int,
    tol_step: float,
    layout: str,
    flush: bool,
    zstd_levels: Sequence[int],
    tag: str | None = None,
) -> tuple[
    bytes,
    npt.NDArray[np.float64],
    npt.NDArray[np.float64],
    npt.NDArray[np.float64],
    npt.NDArray[np.int64] | None,
]: ...
def update_time_blocks(
    payload: bytes,
    samples: npt.NDArray[np.float64],
    ticks: npt.NDArray[np.int64],
    start_time: int,
    block_duration: int,
    delete_ranges_flat: npt.NDArray[np.int64],
    time_error: float,
    min_bits: int,
    max_bits: int,
    orders_mask: int,
    noise_factor: float,
    target_bits: float,
    grids: int,
    tolerance_exp: int,
    tol_step: float,
    layout: str,
    flush: bool,
    zstd_levels: Sequence[int],
) -> tuple[
    bytes,
    npt.NDArray[np.int64],
    npt.NDArray[np.float64],
    npt.NDArray[np.float64],
    npt.NDArray[np.float64],
    npt.NDArray[np.int64] | None,
]: ...
def replace_time_blocks(
    payload: bytes,
    indices: npt.NDArray[np.int64],
    samples: npt.NDArray[np.float64],
    ticks: npt.NDArray[np.int64],
    start_time: int,
    block_duration: int,
    time_error: float,
    min_bits: int,
    max_bits: int,
    orders_mask: int,
    noise_factor: float,
    target_bits: float,
    grids: int,
    tolerance_exp: int,
    tol_step: float,
    layout: str,
    flush: bool,
    zstd_levels: Sequence[int],
) -> tuple[
    bytes,
    npt.NDArray[np.int64],
    npt.NDArray[np.float64],
    npt.NDArray[np.float64],
    npt.NDArray[np.float64],
    npt.NDArray[np.int64] | None,
]: ...
def snap_ticks(
    ticks: npt.NDArray[np.int64],
    block_sizes: npt.NDArray[np.int64],
    time_error: float,
) -> tuple[npt.NDArray[np.int64], npt.NDArray[np.int64]]: ...
def simd_path() -> Literal["neon", "sse2", "scalar"]: ...
def zstd_version() -> tuple[int, int, int]: ...
