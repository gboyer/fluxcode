# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Garry Boyer
"""Cost of the time axis: bytes and encode/decode time a block group's timestamps add, per timestamp
pattern, on one-minute block groups (60 blocks of 1000) of a 4.12 Hz sine. Single thread. With
--time-error, the same at each time error (Params.time_error), with the largest change to a time.

    uv run python bench/time_axis.py [--reps 20] [--time-error 0.02,0.05,0.1]
"""

import argparse
import time

import numpy as np

import signewton.codec
from signewton.codec import _format, _reference_decoder
from tests._signals import MINUTE, clock_minute, minute

START_NS = 1_790_000_000_000_000_000  # 2026-09-21, in ns since 1970
MS = 1_000_000


def patterns(rng):
    """(name, int64 ns ticks) of MINUTE samples each."""
    index = np.arange(MINUTE)
    gaps = np.ones(MINUTE, np.int64)
    gaps[rng.choice(MINUTE, 20, replace=False)] = rng.integers(2, 500, 20)
    deadband = np.where(
        rng.random(MINUTE) < 0.05,
        rng.integers(1, 60_000, MINUTE),
        rng.integers(1, 20, MINUTE),
    )
    return [
        ("grid: regular 1 kHz", clock_minute("grid", 1)),
        ("grid + a few gaps (2 per minute)", clock_minute("grid+gaps", 1)),
        ("noisy clock (σ=20 µs, µs resolution)", clock_minute("noisy", 1)),
        ("1 kHz, 20 gaps", START_NS + np.cumsum(gaps) * MS),
        (
            "1 kHz, 1% dropped",
            START_NS
            + np.sort(rng.choice(MINUTE * 101 // 100, MINUTE, replace=False)) * MS,
        ),
        (
            "drifting clock (0.99998 ms)",
            START_NS + np.round(index * 0.99998731 * MS).astype(np.int64),
        ),
        (
            "jitter σ=10 µs, ns resolution",
            START_NS
            + np.round((index + rng.normal(0, 0.01, MINUTE)) * MS).astype(np.int64),
        ),
        (
            "jitter σ=10 µs, µs resolution",
            START_NS
            + (index * 1000 + np.round(rng.normal(0, 10, MINUTE))).astype(np.int64)
            * 1000,
        ),
        (
            "Poisson events, mean 1 ms, µs",
            START_NS
            + np.cumsum(np.round(rng.exponential(1000, MINUTE))).astype(np.int64)
            * 1000,
        ),
        (
            "Poisson events, mean 1 ms, ns",
            START_NS
            + np.cumsum(np.round(rng.exponential(MS, MINUTE))).astype(np.int64),
        ),
        ("deadband logging, ms grid", START_NS + np.cumsum(deadband) * MS),
        (
            "bursts 10 kHz / idle",
            START_NS + np.cumsum(np.where(index % 1000 < 900, 100_000, 5 * MS)),
        ),
    ]


def best(func, reps):
    fastest = np.inf
    for _ in range(reps):
        started = time.perf_counter()
        func()
        fastest = min(fastest, time.perf_counter() - started)
    return fastest * 1e6


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--reps", type=int, default=20)
    parser.add_argument(
        "--time-error",
        default="",
        help="comma-separated time errors to compare (Params.time_error)",
    )
    args = parser.parse_args()
    if args.time_error:
        compare_time_errors([float(e) for e in args.time_error.split(",")], args.reps)
        return
    values = minute("sin-4.12hz", 1)
    plain_group = signewton.codec.encode_group(values, block_len=1000).payload
    plain_encode = best(
        lambda: signewton.codec.encode_group(values, block_len=1000), args.reps
    )
    plain_decode = best(lambda: signewton.codec.decode_group(plain_group), args.reps)
    print(
        f"values only: {len(plain_group)} bytes, encode {plain_encode:.0f} µs, decode {plain_decode:.0f} µs per block group\n"
    )
    print(
        "| timestamps | irregular blocks | time bytes | time bits/sample | encode +µs | decode +µs |"
    )
    print("|---|---|---|---|---|---|")
    for name, ticks in patterns(np.random.default_rng(0)):
        times = ticks.view("datetime64[ns]")
        group = signewton.codec.encode_group(
            values, times=times, block_len=1000
        ).payload
        decoded = signewton.codec.decode_group(group)
        assert decoded.times is not None and np.array_equal(decoded.times, times)
        # The values mustn't depend on the time axis (fails on a stale numba cache: see README)
        assert np.array_equal(
            decoded.values, signewton.codec.decode_group(plain_group).values
        )
        parsed = _reference_decoder.decode_detailed(group)
        num_irregular = int(
            np.count_nonzero(parsed.flags & _format.BLOCK_FLAG_IRREGULAR_TIME)
        )
        extra_bytes = len(group) - len(plain_group)
        encode_time = (
            best(
                lambda times=times: signewton.codec.encode_group(
                    values, times=times, block_len=1000
                ),
                args.reps,
            )
            - plain_encode
        )
        decode_time = (
            best(lambda group=group: signewton.codec.decode_group(group), args.reps)
            - plain_decode
        )
        print(
            f"| {name} | {num_irregular}/60 | {extra_bytes} | {8 * extra_bytes / MINUTE:.3f} | "
            f"{encode_time:.0f} | {decode_time:.0f} |"
        )


def compare_time_errors(time_errors, reps):
    """Bytes, added encode/decode time and the largest change to a time (in median intervals) per
    pattern and time error."""
    values = minute("sin-4.12hz", 1)
    plain_group = signewton.codec.encode_group(values, block_len=1000).payload
    plain_encode = best(
        lambda: signewton.codec.encode_group(values, block_len=1000), reps
    )
    plain_decode = best(lambda: signewton.codec.decode_group(plain_group), reps)
    plain_bytes = len(plain_group)
    errors = [0.0, *time_errors]
    print(
        f"values only: {plain_bytes} bytes, encode {plain_encode:.0f} µs, decode {plain_decode:.0f} µs per block group; "
        "cells: bytes the times add, encode/decode time they add (share of values-only), irregular blocks, "
        "largest move in median intervals\n"
    )
    print("| timestamps | " + " | ".join(f"e = {e:g}" for e in errors) + " |")
    print("|---|" + "---|" * len(errors))
    rng = np.random.default_rng(1)
    index = np.arange(MINUTE)
    jitter = np.round(rng.normal(0, 10_000, MINUTE)).astype(np.int64)
    free_running = (
        [  # off the epoch's grid: the clock's own phase
            (
                f"jitter σ=10 µs, ns, phase {phase // 1000} µs",
                np.maximum.accumulate(START_NS + phase + index * MS + jitter),
            )
            for phase in (25_000, 50_000, 123_000)
        ]
        + [
            (
                "drift + jitter σ=10 µs, phase 37 µs",
                np.maximum.accumulate(
                    START_NS
                    + 37_000
                    + np.round(index * 0.99998731 * MS).astype(np.int64)
                    + jitter
                ),
            )
        ]
        + [
            # periods no 1-2-5 step divides: each block fits a lattice of its own
            (
                f"{hz} Hz, jitter 0.5%",
                np.maximum.accumulate(
                    START_NS
                    + np.round(
                        index * 1e9 / hz + rng.normal(0, 0.005e9 / hz, MINUTE)
                    ).astype(np.int64)
                ),
            )
            for hz in (1024, 60)
        ]
    )
    for name, ticks in patterns(np.random.default_rng(0)) + free_running:
        times = ticks.view("datetime64[ns]")
        median = float(np.median(np.diff(ticks)))
        cells = []
        for time_error in errors:
            params = signewton.codec.Params(time_error=time_error)
            group = signewton.codec.encode_group(
                values, params, times=times, block_len=1000
            ).payload
            decoded = signewton.codec.decode_group(group)
            assert decoded.times is not None
            moved = np.abs(decoded.times.view(np.int64) - ticks).max() / median
            encode_time = (
                best(
                    lambda params=params, times=times: signewton.codec.encode_group(
                        values, params, times=times, block_len=1000
                    ),
                    reps,
                )
                - plain_encode
            )
            decode_time = (
                best(lambda group=group: signewton.codec.decode_group(group), reps)
                - plain_decode
            )
            parsed = _reference_decoder.decode_detailed(group)
            irregular = int(
                np.count_nonzero(parsed.flags & _format.BLOCK_FLAG_IRREGULAR_TIME)
            )
            cell = (
                f"{len(group) - plain_bytes} B, +{encode_time:.0f}/+{decode_time:.0f} µs "
                f"(+{100 * encode_time / plain_encode:.0f}%/+{100 * decode_time / plain_decode:.0f}%), {irregular}/60"
            )
            cells.append(cell if time_error == 0 else f"{cell}, max {moved:.3f}")
        print(f"| {name} | " + " | ".join(cells) + " |")


if __name__ == "__main__":
    main()
