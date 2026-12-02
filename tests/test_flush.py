# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Garry Boyer
"""Params.effort: block flushing inside the block group's one zstd frame, the heuristic layout and the
zstd level. The frame stays an ordinary one (content size recorded, one-shot decodable), the
heuristic picks a layout from the residuals' high byte, and no effort changes the decoded values.
"""

import numpy as np
import pytest
import zstandard

import signewton.codec
from signewton.codec import Params, _compress, _format
from signewton.codec._types import MAX_EFFORT, MIN_EFFORT
from tests._series import decompress_body
from tests._signals import minute

EFFORTS = range(MIN_EFFORT, MAX_EFFORT + 1)


def body_of(group):
    return decompress_body(group)[1]


def test_every_effort_has_settings():
    assert sorted(_compress.EFFORTS) == list(EFFORTS)
    for bad in (0, MAX_EFFORT + 1, 5.0, True, "5"):
        with pytest.raises(ValueError, match="effort"):
            signewton.codec.encode_group(
                [1.0, 2.0],
                block_len=2,
                effort=bad,  # type: ignore[arg-type]  # ty: ignore[invalid-argument-type]
            )


@pytest.mark.parametrize("kind", ["random-walk", "sin-9.87hz", "linear", "noisy-sine"])
def test_efforts_decode_the_same(kind):
    x = minute(kind, 1)
    x[123] = np.nan  # a flagged block too
    reference = None
    for effort in EFFORTS:
        (group,) = signewton.codec.encode(
            x, block_len=1000, blocks_per_group=60, effort=effort
        ).payloads
        frame = group[_format.HEADER_BYTES :]
        assert zstandard.frame_content_size(frame) == len(body_of(group))
        assert zstandard.ZstdDecompressor().decompress(frame) == bytes(
            body_of(group)
        )  # one shot, no section lengths
        values = signewton.codec.decode_group(group).values
        if reference is None:
            reference = values
        np.testing.assert_array_equal(values, reference)


def test_large_group_is_smaller_flushed():
    (group,) = signewton.codec.encode(
        minute("random-walk", 3), block_len=1000, blocks_per_group=60, effort=5
    ).payloads
    assert len(group) - _format.HEADER_BYTES < len(
        zstandard.ZstdCompressor(level=3).compress(bytes(body_of(group)))
    )


def test_heuristic_choice():
    # The random walk at full precision (the floor would coarsen it, ENCODER §5.2): wide residuals, bit planes
    for kind, byte, floor in (
        ("sin-4.12hz", True, 0.25),
        ("random-walk", False, 0),
        ("chirp", False, 0.25),
        ("noisy-sine", True, 0.25),
    ):
        (group,) = signewton.codec.encode(
            minute(kind, 5),
            Params(noise_floor_sigma=floor),
            block_len=1000,
            blocks_per_group=60,
            effort=2,
        ).payloads
        assert _format.unpack_header(group).byte_planes is byte, kind


@pytest.mark.parametrize(
    "kind",
    ["sin-9.87hz", "random-walk", "noisy-sine", "chirp", "gauss-spikes", "quadratic"],
)
def test_higher_efforts_are_never_larger(kind):
    """Effort 9 tries every candidate of effort 5 (and zstd 9), so no block group grows from 5 to 9
    (noisy-sine seed 1 was larger at zstd 9 alone).
    """
    for seed in (1, 6):
        x = minute(kind, seed)
        sizes = [
            len(
                signewton.codec.encode(
                    x, block_len=1000, blocks_per_group=60, effort=effort
                ).payloads[0]
            )
            for effort in (9, 5)
        ]
        assert sizes == sorted(sizes), seed


def test_efforts_trade_size():
    kinds = ("sin-9.87hz", "random-walk", "noisy-sine", "chirp", "gauss-spikes")

    def size(effort):
        return sum(
            len(
                signewton.codec.encode(
                    minute(kind, 6),
                    block_len=1000,
                    blocks_per_group=60,
                    effort=effort,
                ).payloads[0]
            )
            for kind in kinds
        )

    assert (
        size(5) <= size(4) <= 1.03 * size(5)
    )  # flushed against one block run: smaller in total, not per block group
    assert size(4) <= size(2) <= size(1)
