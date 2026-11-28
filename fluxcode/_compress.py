# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Garry Boyer
"""Compression effort policy and ``fluxcode_rs`` Rust backend loader."""

import importlib
from collections.abc import Sequence
from typing import Literal, NamedTuple, Protocol, cast

import numpy as np

RUST_INTERFACE_VERSION: int = 11
"""Lockstep version guard matching ``fluxcode_rs.INTERFACE_VERSION``.

``fluxcode`` and ``fluxcode_rs`` are always developed and deployed in lockstep (no
cross-version ABI compatibility is intended). Bump this whenever the Python<->Rust
boundary changes.
"""


class _RustAccelerator(Protocol):
    """Structural typing contract for the ``fluxcode_rs`` Rust extension module."""

    INTERFACE_VERSION: int
    FLUSH_MIN_DENSITY: int
    BYTE_PLANES_BIT: int
    BYTE_PLANES_MAX_SHARE: float

    def compress_group(
        self,
        block_flags: np.ndarray,
        block_sizes: np.ndarray,
        grid_exponents: np.ndarray,
        grid_scales: np.ndarray,
        block_anchors: np.ndarray,
        residuals: np.ndarray,
        sample_codes: np.ndarray,
        escaped_values: np.ndarray,
        layout: str,
        flush: bool,
        zstd_levels: Sequence[int],
    ) -> bytes: ...

    def pack_group(
        self,
        body: np.ndarray,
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
        self, payload: bytes
    ) -> tuple[np.ndarray, np.ndarray | None, int, np.ndarray]: ...

    def encode_value_columns(
        self,
        samples: np.ndarray,
        block_sizes: np.ndarray,
        ticks: np.ndarray,
        time_flags: np.ndarray,
        min_bits: int,
        max_bits: int,
        orders_mask: int,
        noise_factor: float,
        target_bits: float,
        grids: int,
        tolerance_exp: int,
        tol_step: float,
    ) -> tuple[
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
    ]: ...

    def encode_untimed_group(
        self,
        samples: np.ndarray,
        block_sizes: np.ndarray,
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
    ) -> tuple[bytes, np.ndarray, np.ndarray, np.ndarray]: ...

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
        tolerance_exp: int,
        tol_step: float,
        layout: str,
        flush: bool,
        zstd_levels: Sequence[int],
    ) -> tuple[bytes, np.ndarray, np.ndarray, np.ndarray, np.ndarray | None]: ...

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
        tolerance_exp: int,
        tol_step: float,
        layout: str,
        flush: bool,
        zstd_levels: Sequence[int],
    ) -> tuple[
        bytes, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray | None
    ]: ...

    def encode_time_blocks(
        self,
        samples: np.ndarray,
        ticks: np.ndarray,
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
    ) -> tuple[bytes, np.ndarray, np.ndarray, np.ndarray, np.ndarray | None]: ...

    def update_time_blocks(
        self,
        payload: bytes,
        samples: np.ndarray,
        ticks: np.ndarray,
        start_time: int,
        block_duration: int,
        delete_ranges_flat: np.ndarray,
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
        bytes, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray | None
    ]: ...

    def replace_time_blocks(
        self,
        payload: bytes,
        indices: np.ndarray,
        samples: np.ndarray,
        ticks: np.ndarray,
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
        bytes, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray | None
    ]: ...

    def snap_ticks(
        self,
        ticks: np.ndarray,
        block_sizes: np.ndarray,
        time_error: float,
    ) -> tuple[np.ndarray, np.ndarray]: ...

    def simd_path(self) -> Literal["neon", "sse2", "scalar"]: ...

    def zstd_version(self) -> tuple[int, int, int]: ...


def _load_rust() -> _RustAccelerator:
    """Loads the required ``fluxcode_rs`` Rust extension and checks its interface
    version.
    """
    try:
        module = importlib.import_module("fluxcode_rs")
    except ImportError as exc:
        raise ImportError(
            "fluxcode requires the compiled Rust extension 'fluxcode_rs'; "
            "build or install it "
            "(e.g. maturin develop --release -m rust/crates/fluxcode-py/Cargo.toml)"
        ) from exc
    found = getattr(module, "INTERFACE_VERSION", None)
    if found != RUST_INTERFACE_VERSION:
        raise ImportError(
            f"installed fluxcode_rs interface version {found} does not match "
            f"expected version {RUST_INTERFACE_VERSION}; rebuild fluxcode_rs"
        )
    return cast(_RustAccelerator, module)


_rust: _RustAccelerator = _load_rust()
"""Compiled Rust codec backend (``fluxcode_rs``)."""


class Effort(NamedTuple):
    """Compression policy for a single ``Params.effort`` level.

    Attributes:
        layout: ``"heuristic"`` (choose byte vs. bit planes from residual width and
            compress once) or ``"best"`` (compress both layouts and keep the smaller
            frame).
        flush: Whether to end a zstd block after the metadata columns and each dense
            residual plane.
        zstd_levels: Tuple of zstd compression levels to try, keeping the smallest
            output.
    """

    layout: str
    flush: bool
    zstd_levels: tuple[int, ...]


EFFORTS: dict[int, Effort] = {
    1: Effort("heuristic", False, (1,)),
    2: Effort("heuristic", False, (3,)),
    **dict.fromkeys(range(3, 5), Effort("best", False, (3,))),
    **dict.fromkeys(range(5, 9), Effort("best", True, (3,))),
    9: Effort("best", True, (3, 9)),
}
"""Mapping from ``Params.effort`` (1..9) to its ``Effort`` policy."""

BYTE_PLANES_BIT: int = 7
BYTE_PLANES_MAX_SHARE: float = 0.01
"""Heuristic layout threshold: pick byte planes when fewer than 1% of zigzagged
residuals reach 2^7.
"""

FLUSH_MIN_DENSITY: int = 16
"""Minimum non-zero byte fraction (``> 1 / 16``) for a residual plane to earn its own
zstd block.
"""
