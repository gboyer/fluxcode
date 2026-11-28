# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Garry Boyer
"""Wire-format decoding and reference assembly helpers for ``fluxcode.verify``."""

import numpy as np

from . import _reference_decoder
from ._reference_decoder import DecodedWithMetadata
from ._verify_common import Violation

Decoded = DecodedWithMetadata


def decode(group: bytes) -> Decoded:
    """Decompresses and decodes ``group`` via the independent pure-Python reference
    decoder, extracting per-block grid metadata and escaped sample masks.
    """
    return _reference_decoder.decode_detailed(group)


def decode_or_report(group: bytes, found: list[Violation]) -> Decoded | None:
    """Decodes ``group``, appending a ``"decode"`` violation and returning None on any
    error.
    """
    try:
        return decode(group)
    except Exception as exc:
        found.append(Violation("decode", -1, f"{type(exc).__name__}: {exc}"))
        return None


def block_positions(
    offsets: np.ndarray, which: np.ndarray, sizes: np.ndarray
) -> np.ndarray:
    """Returns flat sample indices of the blocks selected by boolean mask ``which``, in
    block order.
    """
    lengths = np.where(which, sizes, 0)
    return np.asarray(
        np.arange(int(lengths.sum()))
        + np.repeat(offsets[:-1] - (np.cumsum(lengths) - lengths), lengths),
        dtype=np.int64,
    )


def assemble(
    sizes: np.ndarray,
    sources: np.ndarray,
    values: list[np.ndarray],
    ticks: list[np.ndarray] | None,
    positions: list[np.ndarray],
) -> tuple[np.ndarray, np.ndarray | None]:
    """Interleaves blocks from multiple source arrays according to per-block ``sources``
    indices.
    """
    out_values = np.empty(int(sizes.sum()))
    out_ticks = None if ticks is None else np.empty(out_values.shape[0], np.int64)
    sample_sources = np.repeat(sources, sizes)
    for source_idx, source_positions in enumerate(positions):
        target = sample_sources == source_idx
        out_values[target] = values[source_idx][source_positions]
        if out_ticks is not None and ticks is not None:
            out_ticks[target] = ticks[source_idx][source_positions]
    return out_values, out_ticks
