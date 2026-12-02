# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Garry Boyer
"""upsert holds a re-encoded block's stored decisions (ENCODER.md §6): its grid, and its kept
samples' escapes, while they stay admissible for the merged block, and re-decides once the
block grows across a power of two. Kept samples then move only when the merged block forces
it, or at a re-decision."""

import numpy as np
import pytest

import signewton.codec
from signewton.codec import Params, verify
from signewton.codec import _verify_decode as vd
from signewton.codec._format import BLOCK_FLAG_DECIMAL

SP = 1000


def timed_block(x, params, tol=0.0):
    t = np.arange(len(x), dtype=np.int64) * SP
    g = signewton.codec.encode_blocks(
        x, [len(x)], params, times=t, time_unit="ms", absolute_tolerance=tol
    ).payload
    return g, t


def upsert_checked(g, values, ticks, params, tol=0.0, block_sizing=65_535):
    result = signewton.codec.upsert(
        g,
        values,
        ticks,
        params,
        block_sizing=block_sizing,
        time_unit="ms",
        absolute_tolerance=tol,
    )
    assert (
        verify.upsert(
            result, g, values, ticks, params, time_unit="ms", absolute_tolerance=tol
        )
        == []
    )
    return result.payload


def ticks_of(g):
    ticks = vd.decode(g).ticks
    assert ticks is not None
    return ticks


def kept(g_new, t0):
    return signewton.codec.decode_group(g_new).values[
        np.searchsorted(ticks_of(g_new), t0)
    ]


@pytest.mark.parametrize(
    "x,params,tol",
    [
        # The rational search fit a scaled grid with help of a sample it then rounded to 0;
        # re-deciding the merged block drops it, moving -2720.244... to -2720.
        (
            np.array([-2720.25, -0.125] + [0.0] * 8),
            Params(min_quantize_bits=11, max_quantize_bits=12),
            0.0,
        ),
        # With a tolerance, re-deciding fits a different scaled grid and moves every sample.
        (
            np.array(([481.875] * 6 + [-113.09] * 2) * 2),
            Params(
                min_quantize_bits=14,
                diff_orders={2},
                noise_floor_sigma=0,
                grids="rational",
            ),
            0.05,
        ),
    ],
    ids=["scaled grid", "tolerance grid"],
)
def test_held_grid_keeps_kept_samples(x, params, tol):
    """Upserting a sample onto the block (a copy of a decoded value) keeps every stored sample
    bit for bit; re-deciding the grid (main before holding) moved all of them every time."""
    g, t0 = timed_block(x, params, tol)
    before = signewton.codec.decode_group(g).values
    for i in range(len(x) - 1):
        g2 = upsert_checked(g, [before[i]], t0[i : i + 1] + 1, params, tol)
        np.testing.assert_array_equal(kept(g2, t0), before)


def test_held_escapes_stay_exact():
    """A kept escape isn't re-rounded on the full range's step when a new outlier widens the
    range: it is stored as it was. (Escapes exact in float32 are never rounded, so the outlier
    sits near 1e9, where its first rounding, on 2^-7, needs 37 significant bits.)"""
    rng = np.random.default_rng(1)
    x = 1e9 + rng.normal(size=200)
    x[50] = 1e9 + 500.123456789
    params = Params(noise_floor_sigma=0)
    g, t0 = timed_block(x, params)
    first = vd.decode(g)
    assert first.escaped_samples[50]
    before = first.values
    assert np.float32(before[50]) != before[50]
    g2 = upsert_checked(g, [1e9 - 4000.0], np.array([77 * SP + 1]), params)
    np.testing.assert_array_equal(kept(g2, t0), before)
    after = vd.decode(g2)
    assert after.escaped_samples[np.searchsorted(ticks_of(g2), t0[50])]


def test_inadmissible_grid_falls_back():
    """A new sample off the stored decimal grid takes the fresh path, within its bounds."""
    x = np.round(np.cumsum(np.random.default_rng(2).normal(size=300)), 2)
    params = Params(noise_floor_sigma=0)  # exact cents
    g, t0 = timed_block(x, params)
    assert vd.decode(g).flags[0] & BLOCK_FLAG_DECIMAL
    g2 = upsert_checked(g, [1.234567891], np.array([10 * SP + 1]), params)
    assert not vd.decode(g2).flags[0] & BLOCK_FLAG_DECIMAL


@pytest.mark.parametrize("added,redecided", [(27, False), (28, True)])
def test_power_of_two_growth_redecides(added, redecided):
    """A 100-sample block grown to 127 holds its decision; grown to 128 it is re-decided, and
    then encodes exactly as the merged samples would afresh."""
    rng = np.random.default_rng(3)
    x = rng.normal(size=100) * 3 + np.sin(np.arange(100) / 7) * 10
    params = Params(noise_floor_sigma=0.5)
    g, t0 = timed_block(x, params)
    new_t = np.sort(rng.choice(np.arange(99) * SP + 500, added, replace=False))
    new_v = rng.normal(size=added) * 3
    g2 = upsert_checked(g, new_v, new_t, params)
    d = signewton.codec.decode_group(g2)
    assert d.block_sizes.tolist() == [100 + added]
    old = signewton.codec.decode_group(g)
    merged_t = np.concatenate([t0, new_t])
    order = np.argsort(merged_t, kind="stable")
    merged_v = np.concatenate([old.values, new_v])[order]
    fresh = signewton.codec.decode_group(
        signewton.codec.encode_blocks(
            merged_v, [100 + added], params, times=merged_t[order], time_unit="ms"
        ).payload
    )
    if redecided:
        np.testing.assert_array_equal(d.values, fresh.values)
    else:
        np.testing.assert_array_equal(kept(g2, t0), old.values)


def test_mostly_new_block_redecides():
    """After a deletion, a block whose new samples outnumber its kept ones is re-decided: a
    noise-floor step held from 1,000 noisy samples isn't kept for 900 clean ones replacing 990
    of them (it was, 256x coarser than a fresh encode, before the kept-count rule)."""
    rng = np.random.default_rng(4)
    params = Params(noise_floor_sigma=0.5)
    g, t0 = timed_block(rng.normal(size=1000), params)
    new_t = np.arange(900, dtype=np.int64) * SP + 500
    new_v = np.sin(np.arange(900) / 40)
    result = signewton.codec.upsert(
        g,
        new_v,
        new_t,
        params,
        delete_ranges=np.array([[0, 990 * SP]]),
        block_sizing=65_535,
        time_unit="ms",
    )
    assert (
        verify.upsert(
            result,
            g,
            new_v,
            new_t,
            params,
            delete_ranges=np.array([[0, 990 * SP]]),
            time_unit="ms",
        )
        == []
    )
    d = signewton.codec.decode_group(result.payload)
    merged_t = np.concatenate([new_t, t0[990:]])
    merged_v = np.concatenate([new_v, signewton.codec.decode_group(g).values[990:]])
    fresh = signewton.codec.encode_blocks(
        merged_v, [910], params, times=merged_t, time_unit="ms"
    )
    np.testing.assert_array_equal(
        d.values, signewton.codec.decode_group(fresh.payload).values
    )
