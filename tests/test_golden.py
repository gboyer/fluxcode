# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Garry Boyer
"""Golden bytes: SHA-256 of the block group and its index columns for fixed (signal, Params) cases. The
other tests check self-consistency (bounds, fixed point, update); this one catches any change to
what the encoder chooses (noise gate, order pick, decimal grid, target) or to the layout.

When the encoder or format is meant to change, regenerate and commit the new hashes:

    uv run python tests/test_golden.py --update
"""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pytest

import signewton.codec
from signewton.codec import Params
from tests._signals import discrete_minute, minute

GOLDEN = Path(__file__).with_name("golden.json")


def _gaps(x):
    y = x.copy()
    # Scattered NaNs so most blocks are flagged.
    y[np.random.default_rng(0).integers(0, len(y), 300)] = np.nan
    y[5_000:7_500] = np.inf
    y[20_000:21_000] = -np.inf  # a whole block
    return y


def _decimal_walk_f32():
    """A random walk on a 0.01 grid, stored as float32 upstream: decodes as the decimals."""
    k = np.cumsum(np.random.default_rng(2).integers(-300, 301, 60_000)) + 12_345
    return (k / 100).astype(np.float32).astype(np.float64)


def _scaled(x, s):
    return x / np.abs(x).max() * s


VARIABLE_SIZES = [1000, 0, 3, 8, 9, 500, 1001, 0, 0, 2048, 1, 2, 777]


def _encode_fixed(block_len=1000):
    """encode_group in blocks of block_len."""
    return lambda x, params: signewton.codec.encode_group(
        x, params, block_len=block_len
    )


def _encode_variable(x, params):
    """Blocks of every kind of size: empty, short (no analysis), odd, and over 1000."""
    return signewton.codec.encode_blocks(
        x[: sum(VARIABLE_SIZES)], VARIABLE_SIZES, params
    )


def _time_blocks_mask(size: int) -> np.ndarray:
    idx = np.arange(size)
    return ((idx < 12_000) | (idx >= 19_500)) & ((idx < 40_200) | (idx >= 40_350))


def _encode_time_blocks(x, params):
    """One-second blocks of jittered 1 kHz times (µs) with a missing stretch and a gap mid-block."""
    rng = np.random.default_rng(7)
    ticks = (
        1_790_000_000_000_000 + np.arange(x.size) * 1000 + rng.integers(-20, 21, x.size)
    )
    keep = _time_blocks_mask(x.size)
    start_tick = 1_789_999_999_999_000
    sizes = np.bincount((ticks[keep] - start_tick) // 1_000_000)
    return signewton.codec.encode_blocks(
        x[keep],
        sizes,
        params,
        times=ticks[keep].view("datetime64[us]"),
    )


CASES = {
    "linear default": (lambda: minute("linear", 1), Params(), _encode_fixed()),
    "quadratic default": (lambda: minute("quadratic", 1), Params(), _encode_fixed()),
    "sin-50.3hz default": (lambda: minute("sin-50.3hz", 1), Params(), _encode_fixed()),
    "chirp default": (lambda: minute("chirp", 1), Params(), _encode_fixed()),
    "noisy-sine default": (lambda: minute("noisy-sine", 1), Params(), _encode_fixed()),
    "gauss-spikes default": (
        lambda: minute("gauss-spikes", 1),
        Params(),
        _encode_fixed(),
    ),
    "random-walk default": (
        lambda: minute("random-walk", 1),
        Params(),
        _encode_fixed(),
    ),
    "noisy-sine noise off": (
        lambda: minute("noisy-sine", 2),
        Params(noise_floor_sigma=0),
        _encode_fixed(),
    ),
    "chirp target 6": (
        lambda: minute("chirp", 2),
        Params(target_bits_per_sample=6.0),
        _encode_fixed(),
    ),
    "random-walk target 8": (
        lambda: minute("random-walk", 2),
        Params(target_bits_per_sample=8.0),
        _encode_fixed(),
    ),
    "square orders {2}": (
        lambda: minute("square-2.24hz", 1),
        Params(diff_orders={2}),
        _encode_fixed(),
    ),
    "sin-9.87hz 9 bits": (
        lambda: minute("sin-9.87hz", 1),
        Params(min_quantize_bits=4, max_quantize_bits=9),
        _encode_fixed(),
    ),
    "random-walk q0.01": (
        lambda: discrete_minute("random-walk q0.01", 1),
        Params(),
        _encode_fixed(),
    ),
    "sensor-0.1": (lambda: discrete_minute("sensor-0.1", 1), Params(), _encode_fixed()),
    "0.01-grid walk via float32": (
        lambda: _decimal_walk_f32(),
        Params(),
        _encode_fixed(),
    ),
    "noisy-sine adc12 decimal off": (
        lambda: discrete_minute("noisy-sine adc12", 1),
        Params(grids="binary"),
        _encode_fixed(),
    ),
    "noisy-sine with gaps": (
        lambda: _gaps(minute("noisy-sine", 3)),
        Params(),
        _encode_fixed(),
    ),
    "random-walk with gaps target 6": (
        lambda: _gaps(minute("random-walk", 3)),
        Params(target_bits_per_sample=6.0),
        _encode_fixed(),
    ),
    "white noise at 1e-310": (
        lambda: _scaled(np.random.default_rng(1).normal(size=60_000), 1e-310),
        Params(),
        _encode_fixed(),
    ),
    "white noise across +-DBL_MAX": (
        lambda: _scaled(np.random.default_rng(1).normal(size=60_000), 1.7e308),
        Params(),
        _encode_fixed(),
    ),
    "short last block": (
        lambda: minute("sin-4.12hz", 4)[:59_321],
        Params(),
        _encode_fixed(),
    ),
    "block_len 64, 7 blocks": (
        lambda: minute("random-walk", 5)[: 7 * 64],
        Params(),
        _encode_fixed(64),
    ),
    "block_len 1001": (lambda: minute("noisy-sine", 5), Params(), _encode_fixed(1001)),
    "variable blocks": (lambda: minute("random-walk", 6), Params(), _encode_variable),
    "variable blocks q0.01": (
        lambda: discrete_minute("random-walk q0.01", 6),
        Params(),
        _encode_variable,
    ),
    "variable blocks target 6": (
        lambda: minute("chirp", 6),
        Params(target_bits_per_sample=6.0),
        _encode_variable,
    ),
    "time blocks": (
        lambda: discrete_minute("sensor-0.1", 7),
        Params(),
        _encode_time_blocks,
    ),
}


def digest(name):
    make, params, encoder = CASES[name]
    enc = encoder(make(), params)
    h = hashlib.sha256(enc.payload)
    # Hash bit-exact index columns (block_mean uses fastmath/algebraic reassociation,
    # whose last-ULP rounding varies by compiler/ISA and is checked separately).
    for col in (enc.block_min, enc.block_max):
        h.update(np.ascontiguousarray(col, np.float64).tobytes())
    return h.hexdigest()


@pytest.mark.parametrize("name", CASES)
def test_golden(name):
    assert digest(name) == json.loads(GOLDEN.read_text())[name], (
        "encoder output changed; if intended, run: uv run python tests/test_golden.py --update"
    )


@pytest.mark.parametrize("name", CASES)
def test_golden_block_mean(name):
    """Verify enc.block_mean against the exact finite per-block sample mean across all golden cases."""
    make, params, encoder = CASES[name]
    raw = make()
    enc = encoder(raw, params)
    if encoder is _encode_variable:
        values = raw[: sum(VARIABLE_SIZES)]
    elif encoder is _encode_time_blocks:
        values = raw[_time_blocks_mask(raw.size)]
    else:
        values = raw

    block_sizes = signewton.codec.decode_group(enc.payload).block_sizes
    assert len(enc.block_mean) == len(block_sizes)
    assert int(np.sum(block_sizes)) == values.size

    offset = 0
    for idx, size in enumerate(block_sizes):
        blk = values[offset : offset + int(size)]
        offset += int(size)
        finite = blk[np.isfinite(blk)]
        if finite.size == 0:
            assert np.isnan(enc.block_mean[idx]), f"{name} block {idx}"
            continue
        # Shift by midpoint and divide before summing so ±DBL_MAX never overflows.
        mid = 0.5 * float(finite.min()) + 0.5 * float(finite.max())
        expected = mid + float(np.sum((finite - mid) / finite.size))
        scale = float(np.max(np.abs(finite)))
        np.testing.assert_allclose(
            enc.block_mean[idx],
            expected,
            rtol=1e-12,
            atol=1e-12 * scale + 1e-300,
            err_msg=f"{name} block {idx}",
        )


if __name__ == "__main__" and sys.argv[1:] == ["--update"]:
    GOLDEN.write_text(
        json.dumps({name: digest(name) for name in CASES}, indent=1) + "\n"
    )
    print(f"wrote {len(CASES)} hashes to {GOLDEN}")
