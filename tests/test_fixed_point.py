# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Garry Boyer
"""Known breaks of the fixed-point guarantee (ENCODER.md §6: "decode(encode(y)) = y for any
decoded y"), found by the guarantee checks added to the Rust property test and libFuzzer target
(rust/crates/signewton-codec/tests/common/guarantees.rs).

Each case is the smallest ordinary-looking input found for one family; the open ones are strict
xfails, so fixing the encoder turns them into failures to delete the marker (and to drop the
matching ``KnownFixedPointIssue`` arm in guarantees.rs). Every case is within its error bounds:
only the re-encode of the decoded data moves. These are plain re-encodes; ``upsert`` holds a
block's decisions instead (tests/test_upsert_hold.py).
"""

import numpy as np
import pytest

import signewton.codec
from signewton.codec import Params, verify


def moved_on_reencode(
    x: np.ndarray, params: Params, absolute_tolerance: float = 0.0
) -> list[verify.Violation]:
    result = signewton.codec.encode_blocks(
        x, [x.shape[0]], params, absolute_tolerance=absolute_tolerance
    )
    # The first encode itself keeps every guarantee; only the fixed point breaks.
    assert (
        verify.encode_blocks(
            result,
            x,
            [x.shape[0]],
            params,
            absolute_tolerance=absolute_tolerance,
        )
        == []
    )
    return verify.fixed_point(
        result.payload, params, absolute_tolerance=absolute_tolerance
    )


@pytest.mark.xfail(strict=True, reason="noise floor step not idempotent")
def test_noise_floor_step_default_params():
    """Default Params: quantizing adds variance (σ'² ≈ σ² + q²/12), so when f·σ sits just under
    a power of two the decoded block's noise-floor step doubles, moving
    about half the samples."""
    x = np.random.default_rng(417).normal(size=200)
    x[0] = 1e4
    assert moved_on_reencode(x, Params()) == []


def test_escape_decision_holds_on_reencode():
    """The first encode escapes the 19 outliers and quantizes the bulk on 1/8. The decoded
    block used to escape none (4 bits over the outliers' range then rounded the whole bulk to 0,
    and 400 to 384): its outliers, stored rounded to 384, moved the mean just past the old
    heuristic pre-check (within 5% of an end). The exact end-gap pre-check has no such edge."""
    x = np.random.default_rng(118).uniform(-1, 1, 400)
    x[::22] = 400.0
    params = Params(min_quantize_bits=3, max_quantize_bits=4, noise_floor_sigma=0)
    assert moved_on_reencode(x, params) == []


@pytest.mark.xfail(strict=True, reason="escape decision flips at its robust thresholds")
def test_escape_decision_low_bits_tolerance():
    """The exact escape shortcut removed the common flip (test above); this rarer one (1 in
    600,000 property-test cases) is the full test's own thresholds. At 1-2 bits with an
    absolute tolerance of 0.5, the first encode escapes the three -9999 glitches and stores the
    slow decay as 10 and 11; the decoded block escapes none, and 2 bits over the glitches'
    range round the decay to 0 (and the glitches to -10,000). upsert holds the escapes instead
    (no move)."""
    t = np.arange(54)
    x = 11.0 - 0.5 * (t / 53) ** 2
    x[[10, 11, 43]] = -9999.0
    params = Params(min_quantize_bits=1, max_quantize_bits=2)
    assert moved_on_reencode(x, params, absolute_tolerance=0.5) == []


@pytest.mark.xfail(strict=True, reason="scaled grid fitted with help of moved samples")
def test_scaled_grid_lost_on_reencode():
    """The rational search fits a scaled grid that -0.125 helps pick and that then rounds
    -0.125 to 0; the decoded block (one nonzero sample) no longer supports that grid, and
    -2720.244... re-encodes as -2720."""
    x = np.array([-2720.25, -0.125] + [0.0] * 8)
    params = Params(min_quantize_bits=11, max_quantize_bits=12)
    assert moved_on_reencode(x, params) == []


@pytest.mark.xfail(strict=True, reason="tolerance re-fits a different scaled grid")
def test_tolerance_scaled_grid_refit():
    """With absolute_tolerance=0.05 on the rational grids, the decoded block fits a different
    scaled grid (exponent -8 -> 9) and moves again by up to 0.008."""
    x = np.array(([481.875] * 6 + [-113.09] * 2) * 2)
    params = Params(
        min_quantize_bits=14, diff_orders={2}, noise_floor_sigma=0, grids="rational"
    )
    assert moved_on_reencode(x, params, absolute_tolerance=0.05) == []


@pytest.mark.xfail(strict=True, reason="range overflowing float64")
def test_extreme_range_step_bump():
    """A range over float64's (-DBL_MAX to 8.8e304) decodes the zeros as 1.996e292 (within the
    range bound), and the decoded block re-encodes on a 2x coarser step."""
    x = np.array([-np.finfo(float).max, 8.777798510069902e304] + [0.0] * 62)
    params = Params(min_quantize_bits=3, max_quantize_bits=10, grids="binary")
    assert moved_on_reencode(x, params) == []


def test_tolerance_on_power_of_two_grids_is_a_fixed_point():
    """The tolerance case above holds on the grids without a rational search: the drift is the
    scaled-grid refit, not the tolerance."""
    x = np.array(([481.875] * 6 + [-113.09] * 2) * 2)
    for grids in ("binary", "decimal"):
        params = Params(
            min_quantize_bits=14, diff_orders={2}, noise_floor_sigma=0, grids=grids
        )
        assert moved_on_reencode(x, params, absolute_tolerance=0.05) == []
