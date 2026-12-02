# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Garry Boyer
"""Compression effort policy and ``signewton_rs`` Rust backend loader."""

import importlib
from collections.abc import Mapping
from types import MappingProxyType
from typing import Literal, NamedTuple, Protocol, cast

import numpy as np

RUST_INTERFACE_VERSION: int = 20
"""Lockstep version guard matching ``signewton_rs.INTERFACE_VERSION``.

``signewton.codec`` and ``signewton_rs`` are always developed and deployed in lockstep
(no cross-version ABI compatibility is intended). Bump this whenever the Python<->Rust
boundary changes.
"""


class _RustAccelerator(Protocol):
    """Structural typing contract for the ``signewton_rs`` Rust extension module."""

    INTERFACE_VERSION: int
    FLUSH_MIN_DENSITY: int
    FLUSH_MIN_PLANE_BYTES: int
    SERIES_FLUSH_MIN_BYTES: int
    BYTE_PLANES_BIT: int
    BYTE_PLANES_MAX_SHARE: float
    TRIAL_MIN_PLANE_BYTES: int
    ENTROPY_FLUSH_PENALTY_BYTES: int
    NOISE_GATE: float

    def decode_group(
        self, payload: bytes
    ) -> tuple[
        np.ndarray,
        np.ndarray | None,
        int,
        np.ndarray,
        tuple[list[str], np.ndarray] | None,
    ]: ...

    def encode_group(
        self,
        samples: np.ndarray,
        block_sizes: np.ndarray,
        ticks: np.ndarray | None,
        time_unit: int,
        time_error: float,
        snap: bool,
        min_bits: int,
        max_bits: int,
        orders_mask: int,
        noise_factor: float,
        target_bits: float,
        grids: int,
        absolute_tolerance: float,
        effort: int,
        tag: str | None = None,
    ) -> tuple[bytes, np.ndarray, np.ndarray, np.ndarray, np.ndarray | None]: ...

    def encode_tagged_group(
        self,
        tags: list[str],
        samples: np.ndarray,
        block_sizes: np.ndarray,
        series_block_counts: np.ndarray,
        ticks: np.ndarray | None,
        time_unit: int,
        time_error: float,
        min_bits: int,
        max_bits: int,
        orders_mask: int,
        noise_factor: float,
        target_bits: float,
        grids: int,
        absolute_tolerances: np.ndarray,
        effort: int,
        order: str,
    ) -> tuple[
        tuple[bytes, np.ndarray, np.ndarray, np.ndarray, np.ndarray | None],
        np.ndarray,
    ]: ...

    def update_group(
        self,
        payload: bytes,
        indices: np.ndarray,
        samples: np.ndarray,
        block_sizes: np.ndarray,
        ticks: np.ndarray | None,
        time_error: float,
        min_bits: int,
        max_bits: int,
        orders_mask: int,
        noise_factor: float,
        target_bits: float,
        grids: int,
        absolute_tolerance: float,
        effort: int,
    ) -> tuple[
        bytes, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray | None
    ]: ...

    def split_tagged_group(
        self,
        payload: bytes,
        tags: list[str] | None,
        effort: int,
        keep_tag: bool,
    ) -> list[tuple[str, bytes]]: ...

    def slice_group_blocks(
        self,
        payload: bytes,
        start_block: int,
        end_block: int,
        effort: int,
    ) -> bytes: ...

    def concat_groups(
        self,
        payloads: list[bytes],
        effort: int,
    ) -> bytes: ...

    def upsert_group(
        self,
        payload: bytes,
        samples: np.ndarray,
        ticks: np.ndarray,
        delete_ranges_flat: np.ndarray,
        start_time: int | None,
        end_time: int | None,
        fixed_block_len: int | None,
        preferred_size: int,
        preferred_durations: np.ndarray | None,
        max_block_len: int,
        min_bits: int,
        max_bits: int,
        orders_mask: int,
        noise_factor: float,
        target_bits: float,
        grids: int,
        absolute_tolerance: float,
        effort: int,
    ) -> tuple[
        bytes, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray | None
    ]: ...

    def snap_ticks(
        self,
        ticks: np.ndarray,
        block_sizes: np.ndarray,
        time_error: float,
    ) -> tuple[np.ndarray, np.ndarray]: ...

    def time_block_sizes(
        self,
        ticks: np.ndarray,
        preferred_size: int,
        preferred_durations: np.ndarray,
        max_block_len: int,
    ) -> np.ndarray: ...

    def contiguous_ranges(
        self,
        ticks: np.ndarray,
        max_gap: int | None = None,
        deadband: int | None = None,
    ) -> np.ndarray: ...

    def effort_policy(self, effort: int) -> tuple[str, bool, list[int]]: ...

    def estimate_noise(
        self,
        samples: np.ndarray,
        ticks: np.ndarray | None = None,
    ) -> tuple[float, float]: ...

    def simd_path(self) -> Literal["neon", "sse2", "scalar"]: ...

    def zstd_version(self) -> tuple[int, int, int]: ...


def _load_rust() -> _RustAccelerator:
    """Loads the required ``signewton_rs`` Rust extension and checks its interface
    version.
    """
    try:
        module = importlib.import_module("signewton_rs")
    except ImportError as exc:
        raise ImportError(
            "signewton.codec requires the compiled Rust extension 'signewton_rs'; "
            "build or install it "
            "(e.g. maturin develop --release -m rust/crates/signewton-py/Cargo.toml)"
        ) from exc
    found = getattr(module, "INTERFACE_VERSION", None)
    if found != RUST_INTERFACE_VERSION:
        raise ImportError(
            f"installed signewton_rs interface version {found} does not match "
            f"expected version {RUST_INTERFACE_VERSION}; rebuild signewton_rs"
        )
    return cast(_RustAccelerator, module)


_rust: _RustAccelerator = _load_rust()
"""Compiled Rust codec backend (``signewton_rs``)."""


class Effort(NamedTuple):
    """Compression policy for a single ``effort`` level, from ``signewton-codec``.

    Attributes:
        layout: ``"heuristic"`` (choose byte vs. bit planes from residual width, per
            series on multi-series tagged groups), ``"best"`` (compress both uniform
            layouts and keep the smaller frame), ``"per_series"`` (per-series zstd
            level-1 trial + gated order-0 entropy flushing on multi-series tagged
            groups; same as ``"best"`` on untagged and single-series groups), or
            ``"best_per_series"`` (tries both ``"per_series"`` and uniform ``"best"``
            on multi-series tagged groups and keeps the smaller frame).
        flush: Whether to end a zstd block after the metadata columns and each dense
            residual plane.
        zstd_levels: Tuple of zstd compression levels to try, keeping the smallest
            output.
    """

    layout: str
    flush: bool
    zstd_levels: tuple[int, ...]


def _load_efforts() -> dict[int, Effort]:
    out: dict[int, Effort] = {}
    for level in range(1, 10):
        layout, flush, levels = _rust.effort_policy(level)
        out[level] = Effort(layout, flush, tuple(levels))
    return out


EFFORTS: Mapping[int, Effort] = MappingProxyType(_load_efforts())
"""Read-only mapping from ``effort`` (1..9) to its ``Effort`` policy (from Rust)."""

BYTE_PLANES_BIT: int = _rust.BYTE_PLANES_BIT
BYTE_PLANES_MAX_SHARE: float = _rust.BYTE_PLANES_MAX_SHARE
"""Heuristic layout threshold: pick byte planes when fewer than 1% of zigzagged
residuals reach 2^7.
"""

FLUSH_MIN_DENSITY: int = _rust.FLUSH_MIN_DENSITY
"""Minimum non-zero byte fraction (``> 1 / 16``) for a residual plane to earn its own
zstd block.
"""

FLUSH_MIN_PLANE_BYTES: int = _rust.FLUSH_MIN_PLANE_BYTES
"""Minimum byte length of a single residual plane for plane-level zstd flushes."""

SERIES_FLUSH_MIN_BYTES: int = _rust.SERIES_FLUSH_MIN_BYTES
"""Minimum byte length on both sides of a series boundary inside a residual plane to
earn a series-boundary zstd flush.
"""

TRIAL_MIN_PLANE_BYTES: int = _rust.TRIAL_MIN_PLANE_BYTES
"""Minimum plane-byte length (512 samples) for a series to run the per-series zstd
level-1 layout trial; shorter series fall back to the 1% wide-residual rule.
"""

ENTROPY_FLUSH_PENALTY_BYTES: int = _rust.ENTROPY_FLUSH_PENALTY_BYTES
"""Minimum order-0 entropy savings (in bytes) required for a series piece inside a
residual plane to trigger an entropy-based zstd block flush.
"""
