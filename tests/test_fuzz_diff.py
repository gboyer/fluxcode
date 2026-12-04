# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Garry Boyer
"""Differential fuzzer comparing the production Rust codec (`signewton.codec`) against the
independent pure-Python reference decoder (`signewton.codec._reference_decoder`) and
post-hoc verifier (`signewton.codec.verify`) across randomized signals, parameters, updates,
time blocks, and corrupt payloads.

Scales via environment variables:
- `SIGNEWTON_FUZZ_ITERS` (default `100`): randomized iterations per test.
- `SIGNEWTON_FUZZ_SEED` (default `20261127`): base seed for deterministic NumPy RNG streams.
"""

from __future__ import annotations

import os

import numpy as np
import zstandard

import signewton.codec
from signewton.codec import Params, _format, verify
from signewton.codec._reference_decoder import decode_group as ref_decode_group

_DCTX = zstandard.ZstdDecompressor()
_CCTX = zstandard.ZstdCompressor(level=1)


def _fuzz_iters() -> int:
    raw = os.environ.get("SIGNEWTON_FUZZ_ITERS")
    if raw is not None:
        val = int(raw)
        if val > 0:
            return val
    return 100


def _fuzz_seed() -> int:
    raw = os.environ.get("SIGNEWTON_FUZZ_SEED")
    return int(raw) if raw is not None else 20261127


def _decompressed_group(payload: bytes) -> tuple[bytes, bytes]:
    hdr_len = _format.HEADER_BYTES + (
        2 if payload[1] & _format.GROUP_FLAG_SERIES else 0
    )
    return (
        payload[:hdr_len],
        _DCTX.decompress(payload[hdr_len:]),
    )


def _assert_values_bit_identical(a: np.ndarray, b: np.ndarray, ctx: str) -> None:
    np.testing.assert_array_equal(np.isnan(a), np.isnan(b), err_msg=ctx)
    not_nan = ~np.isnan(a)
    np.testing.assert_array_equal(
        a[not_nan].view(np.uint64), b[not_nan].view(np.uint64), err_msg=ctx
    )


def _assert_decode_matches_reference(payload: bytes, ctx: str) -> None:
    rs_dec = signewton.codec.decode_group(payload)
    ref_dec = ref_decode_group(payload)
    _assert_values_bit_identical(rs_dec.values, ref_dec.values, f"{ctx} decoded values")
    np.testing.assert_array_equal(rs_dec.block_sizes, ref_dec.block_sizes, err_msg=ctx)
    if ref_dec.times is None:
        assert rs_dec.times is None, ctx
    else:
        assert rs_dec.times is not None, ctx
        assert rs_dec.times.dtype == ref_dec.times.dtype, ctx
        np.testing.assert_array_equal(rs_dec.times, ref_dec.times, err_msg=ctx)
    assert rs_dec.tags == ref_dec.tags, ctx
    if ref_dec.series_block_counts is None:
        assert rs_dec.series_block_counts is None, ctx
    else:
        assert rs_dec.series_block_counts is not None, ctx
        np.testing.assert_array_equal(
            rs_dec.series_block_counts, ref_dec.series_block_counts, err_msg=ctx
        )


def _gen_block(rng: np.random.Generator, length: int) -> np.ndarray:
    if length == 0:
        return np.empty(0, dtype=np.float64)
    kind = int(rng.integers(0, 13))
    dbl_max = np.finfo(np.float64).max
    if kind == 0:
        val = float(
            rng.choice([0.0, -0.0, 1.0, -42.5, 5e-324, 1e-310, dbl_max, -dbl_max])
        )
        return np.full(length, val, dtype=np.float64)
    if kind == 1:
        base = float(rng.uniform(-1e3, 1e3))
        slope = float(rng.uniform(-10.0, 10.0))
        return base + slope * np.arange(length, dtype=np.float64)
    if kind == 2:
        amp = float(10.0 ** rng.uniform(-4.0, 4.0))
        freq = float(rng.uniform(0.01, 0.3))
        return amp * np.sin(np.arange(length) * freq) + rng.normal(
            0.0, amp * 0.002, length
        )
    if kind == 3:
        return np.cumsum(rng.normal(0.0, 1.0, length))
    if kind == 4:
        div = float(rng.choice([10.0, 100.0, 1000.0]))
        base = int(rng.integers(-50_000, 50_000))
        steps = np.cumsum(rng.integers(-15, 16, length))
        return (base + np.clip(steps, -4_000, 4_000)).astype(np.float64) / div
    if kind == 5:
        mode = int(rng.integers(0, 3))
        base = int(rng.integers(-10_000, 10_000))
        idx = base + np.clip(np.cumsum(rng.integers(-10, 11, length)), -3_000, 3_000)
        if mode == 0:
            return idx.astype(np.float64) * 0.05
        if mode == 1:
            return idx.astype(np.float64) / 3.0
        return idx.astype(np.float64) * (10.0 / 4095.0)
    if kind == 6:
        idx = np.cumsum(rng.integers(-20, 21, length)) + int(
            rng.integers(-10_000, 10_000)
        )
        return (idx / 100.0).astype(np.float32).astype(np.float64)
    if kind == 7:
        arr = 5.0 + 0.5 * np.sin(np.arange(length) * 0.05)
        for pos in range(length):
            r = int(rng.integers(0, 20))
            if r == 0:
                arr[pos] = np.nan
            elif r == 1:
                arr[pos] = np.inf
            elif r == 2:
                arr[pos] = -np.inf
            elif r == 3:
                arr[pos] = float(rng.choice([-9999.0, 1e6, -1e9]))
        return arr
    if kind == 8:
        return rng.choice([np.nan, np.inf, -np.inf], size=length).astype(np.float64)
    if kind == 9:
        arr = rng.normal(0.0, 1e-310, length)
        if length >= 2:
            arr[0] = 5e-324
            arr[-1] = -0.0
        return arr
    if kind == 10:
        pool = np.array([dbl_max, -dbl_max, 0.0, -0.0, 1.0, 5e-324, dbl_max * 0.5])
        return rng.choice(pool, size=length).astype(np.float64)
    if kind == 11:
        arr = 10.0 + np.cos(np.arange(length) * 0.02) + rng.normal(0.0, 0.002, length)
        if length >= 10:
            arr[rng.integers(0, length, max(1, length // 20))] = -9999.0
        return arr
    scale = float(10.0 ** rng.uniform(-15.0, 15.0))
    return rng.normal(0.0, scale, length)


def _gen_params(
    rng: np.random.Generator, *, allow_time_error: bool
) -> tuple[Params, float, int]:
    min_bits = int(rng.integers(1, 17))
    max_bits = int(rng.integers(min_bits, 17))
    mask = int(rng.integers(1, 16))
    orders = frozenset(o for o in range(4) if mask & (1 << o))
    noise = 0.0 if rng.random() < 0.5 else float(rng.choice([0.25, 0.5, 1.0, 2.0]))
    target = None if rng.random() < 0.65 else float(rng.choice([6.0, 8.0, 12.0]))
    grids = str(rng.choice(["binary", "decimal", "rational"]))
    abs_tol = (
        0.0 if rng.random() < 0.75 else float(rng.choice([1e-4, 0.01, 0.05, 0.5, 10.0]))
    )
    effort = int(rng.integers(1, 10))
    time_error = (
        0.0
        if not allow_time_error or rng.random() < 0.6
        else float(rng.choice([0.01, 0.05, 0.1]))
    )
    return (
        Params(
            min_quantize_bits=min_bits,
            max_quantize_bits=max_bits,
            diff_orders=orders,
            noise_floor_sigma=noise,
            target_bits_per_sample=target,
            grids=grids,  # type: ignore[arg-type]
            time_error=time_error,
        ),
        abs_tol,
        effort,
    )


def _gen_times(rng: np.random.Generator, n: int) -> np.ndarray:
    unit = str(rng.choice(["s", "ms", "us", "ns"]))
    if n == 0:
        return np.empty(0, dtype=f"datetime64[{unit}]")
    base = int(rng.integers(0, 1_700_000_000))
    mode = int(rng.integers(0, 4))
    if mode == 0:
        step = int(rng.integers(1, 5_000))
        ticks = base + np.arange(n, dtype=np.int64) * step
    elif mode == 1:
        ticks = np.full(n, base, dtype=np.int64)
    elif mode == 2:
        step = int(rng.integers(100, 10_000))
        jitter = max(1, step // 20)
        raw = (
            base
            + np.arange(n, dtype=np.int64) * step
            + rng.integers(-jitter, jitter + 1, n)
        )
        ticks = np.maximum.accumulate(raw)
    else:
        deltas = rng.integers(0, 5_000, n, dtype=np.int64)
        if n > 4 and rng.random() < 0.3:
            deltas[int(rng.integers(1, n))] = int(rng.integers(1 << 32, 1 << 35))
        ticks = base + np.cumsum(deltas)
    return ticks.view(f"datetime64[{unit}]")


def test_fuzz_diff_encode():
    iters = _fuzz_iters()
    rng = np.random.default_rng(_fuzz_seed())

    for i in range(iters):
        num_blocks = int(rng.integers(0, 8))
        sizes: list[int] = []
        blocks: list[np.ndarray] = []
        for _ in range(num_blocks):
            bucket = int(rng.integers(0, 4))
            if bucket == 0:
                length = 0
            elif bucket == 1:
                length = int(rng.integers(1, 9))
            elif bucket == 2:
                length = int(rng.integers(9, 64))
            else:
                length = int(rng.integers(64, 300))
            sizes.append(length)
            blocks.append(_gen_block(rng, length))
        samples = np.concatenate(blocks) if blocks else np.empty(0, dtype=np.float64)
        timed = bool(rng.random() < 0.5)
        times = _gen_times(rng, samples.size) if timed else None
        params, abs_tol, effort = _gen_params(rng, allow_time_error=timed)

        enc = signewton.codec.encode_blocks(
            samples,
            sizes,
            params,
            times=times,
            absolute_tolerance=abs_tol,
            effort=effort,
        )
        _assert_decode_matches_reference(enc.payload, f"encode iter={i} timed={timed}")

        with np.errstate(all="ignore"):
            violations = verify.encode_blocks(
                enc, samples, sizes, params, times=times, absolute_tolerance=abs_tol
            )
            assert not violations, f"encode iter={i} verify violations: {violations}"


def test_fuzz_diff_updates():
    iters = max(25, _fuzz_iters() // 2)
    rng = np.random.default_rng(_fuzz_seed() + 1)

    for i in range(iters):
        mode = i % 3
        if mode == 0:
            # Untimed update.
            sizes = [int(rng.integers(0, 100)) for _ in range(int(rng.integers(2, 6)))]
            samples = (
                np.concatenate([_gen_block(rng, s) for s in sizes])
                if sum(sizes) > 0
                else np.empty(0, dtype=np.float64)
            )
            params, abs_tol, effort = _gen_params(rng, allow_time_error=False)
            base = signewton.codec.encode_blocks(
                samples, sizes, params, absolute_tolerance=abs_tol, effort=effort
            ).payload
            target = int(rng.integers(0, len(sizes)))
            rep = {target: _gen_block(rng, int(rng.integers(0, 80)))}
            if rng.random() < 0.5:
                rep[len(sizes) + int(rng.integers(0, 2))] = _gen_block(
                    rng, int(rng.integers(1, 50))
                )
            upd = signewton.codec.update(
                base, rep, params, absolute_tolerance=abs_tol, effort=effort
            )
            _assert_decode_matches_reference(upd.payload, f"untimed update iter={i}")
            with np.errstate(all="ignore"):
                violations = verify.update(
                    upd, base, rep, params, absolute_tolerance=abs_tol
                )
                assert not violations, f"untimed update iter={i} verify: {violations}"

        elif mode == 1:
            # Timed update (replace + optional append).
            sizes = [int(rng.integers(5, 60)) for _ in range(int(rng.integers(2, 5)))]
            total = sum(sizes)
            samples = np.concatenate([_gen_block(rng, s) for s in sizes])
            step = int(rng.integers(10, 500))
            base_t = np.datetime64("2026-01-01", "us")
            times = base_t + (np.arange(total, dtype=np.int64) * step).astype(
                "timedelta64[us]"
            )
            params, abs_tol, effort = _gen_params(rng, allow_time_error=True)
            enc = signewton.codec.encode_blocks(
                samples,
                sizes,
                params,
                times=times,
                absolute_tolerance=abs_tol,
                effort=effort,
            )
            before_times = signewton.codec.decode_group(enc.payload).times
            assert before_times is not None
            offsets = np.cumsum([0, *sizes])
            target = int(rng.integers(0, len(sizes)))
            t_slice = before_times[offsets[target] : offsets[target + 1]]
            rep_vals = {target: _gen_block(rng, len(t_slice))}
            rep_times = {target: t_slice}
            upd = signewton.codec.update(
                enc.payload,
                rep_vals,
                params,
                times=rep_times,
                absolute_tolerance=abs_tol,
                effort=effort,
            )
            _assert_decode_matches_reference(upd.payload, f"timed update iter={i}")
            with np.errstate(all="ignore"):
                violations = verify.update(
                    upd,
                    enc.payload,
                    rep_vals,
                    params,
                    times=rep_times,
                    absolute_tolerance=abs_tol,
                )
                assert not violations, f"timed update iter={i} verify: {violations}"

        else:
            # encode_blocks + upsert (with sizing and delete_ranges).
            start = np.datetime64("2026-01-01", "ms")
            sizing = signewton.codec.TimeBlockSizing(
                preferred_durations=(np.timedelta64(1, "s"),), preferred_size=20
            )
            ticks_list: list[np.ndarray] = []
            vals_list: list[np.ndarray] = []
            for b in range(5):
                cnt = int(rng.integers(3, 25))
                ticks_list.append(
                    b * 1000 + np.sort(rng.choice(950, cnt, replace=False))
                )
                vals_list.append(_gen_block(rng, cnt))
            times = start + np.concatenate(ticks_list).astype("timedelta64[ms]")
            vals = np.concatenate(vals_list)
            sizes = signewton.codec.time_block_sizes(times, sizing)
            params, abs_tol, effort = _gen_params(rng, allow_time_error=True)
            enc = signewton.codec.encode_blocks(
                vals,
                sizes,
                params,
                times=times,
                absolute_tolerance=abs_tol,
                effort=effort,
            )
            _assert_decode_matches_reference(enc.payload, f"encode_blocks iter={i}")
            with np.errstate(all="ignore"):
                violations = verify.encode_blocks(
                    enc,
                    vals,
                    sizes,
                    params,
                    times=times,
                    absolute_tolerance=abs_tol,
                )
                assert not violations, f"encode_blocks iter={i} verify: {violations}"

            upd_params, upd_tol, upd_effort = _gen_params(rng, allow_time_error=False)
            up_ticks = start + np.array([1050, 1500, 3200], dtype=np.int64).astype(
                "timedelta64[ms]"
            )
            up_vals = _gen_block(rng, 3)
            del_ranges = [
                (
                    start + np.timedelta64(2000, "ms"),
                    start + np.timedelta64(2500, "ms"),
                )
            ]
            upd = signewton.codec.upsert(
                enc.payload,
                up_vals,
                up_ticks,
                upd_params,
                delete_ranges=del_ranges,
                block_sizing=sizing,
                absolute_tolerance=upd_tol,
                effort=upd_effort,
            )
            _assert_decode_matches_reference(upd.payload, f"upsert iter={i}")
            with np.errstate(all="ignore"):
                violations = verify.upsert(
                    upd,
                    enc.payload,
                    up_vals,
                    up_ticks,
                    upd_params,
                    delete_ranges=del_ranges,
                    block_sizing=sizing,
                    absolute_tolerance=upd_tol,
                )
                assert not violations, f"upsert iter={i} verify: {violations}"


def _run_decode(fn, payload: bytes):
    try:
        return ("ok", fn(payload))
    except ValueError as exc:
        return ("ValueError", str(exc))
    except zstandard.ZstdError as exc:
        return ("ZstdError", str(exc))


def test_fuzz_diff_corrupt_payloads():
    """Rust `decode_group` and `_reference_decoder.decode_group` agree on error classes
    and decoded outputs across raw/recompressed mutated payloads.
    """
    iters = _fuzz_iters()
    rng = np.random.default_rng(_fuzz_seed() + 2)
    start = np.datetime64("2026-01-01", "ms")
    times = start + np.arange(20, dtype=np.int64).astype("timedelta64[ms]")

    corpus = [
        signewton.codec.encode_blocks(
            np.array([1.0, np.nan, -9999.0, 4.0, 5.0, 6.0]), [6]
        ).payload,
        signewton.codec.encode_group(
            np.arange(20.0), block_len=10, times=times
        ).payload,
        signewton.codec.encode_blocks(np.empty(0), []).payload,
        signewton.codec.encode_tagged(
            {
                "A": signewton.codec.SeriesInput(np.arange(10.0), times[:10], [4, 6]),
                "B": signewton.codec.SeriesInput(
                    np.arange(10.0) * 2.0, times[10:], [0, 10]
                ),
            },
            order="input",
        ).payload,
    ]
    decompressed = [_decompressed_group(p) for p in corpus]

    for i in range(iters):
        if i % 2 == 0:
            # Raw mutation of compressed payload or random bytes.
            if rng.random() < 0.25:
                payload = rng.bytes(int(rng.integers(0, 64)))
            else:
                buf = bytearray(corpus[int(rng.integers(0, len(corpus)))])
                for _ in range(int(rng.integers(1, 5))):
                    if buf:
                        idx = int(rng.integers(0, len(buf)))
                        buf[idx] ^= 1 << int(rng.integers(0, 8))
                if rng.random() < 0.25 and buf:
                    buf = buf[: int(rng.integers(0, len(buf)))]
                payload = bytes(buf)
        else:
            # Mutate header/body and recompress into a valid zstd frame.
            orig_hdr, orig_body = decompressed[int(rng.integers(0, len(decompressed)))]
            hdr = bytearray(orig_hdr)
            body = bytearray(orig_body)
            for _ in range(int(rng.integers(1, 5))):
                if rng.random() < 0.25 or not body:
                    hdr[int(rng.integers(0, len(hdr)))] = int(rng.integers(0, 256))
                else:
                    body[int(rng.integers(0, len(body)))] = int(rng.integers(0, 256))
            payload = bytes(hdr) + _CCTX.compress(bytes(body))

        rs_kind, rs_res = _run_decode(signewton.codec.decode_group, payload)
        ref_kind, ref_res = _run_decode(ref_decode_group, payload)

        rs_ok = rs_kind == "ok"
        ref_ok = ref_kind == "ok"
        if rs_ok != ref_ok:
            raise AssertionError(
                f"iter={i}: Rust returned {rs_kind} ({rs_res}) "
                f"vs reference {ref_kind} ({ref_res})"
            )
        elif rs_ok:
            _assert_values_bit_identical(
                rs_res.values, ref_res.values, f"corrupt-ok iter={i}"
            )
            np.testing.assert_array_equal(rs_res.block_sizes, ref_res.block_sizes)
            if ref_res.times is None:
                assert rs_res.times is None
            else:
                assert rs_res.times is not None
                np.testing.assert_array_equal(rs_res.times, ref_res.times)
            assert rs_res.tags == ref_res.tags


def test_fuzz_diff_tagged():
    """Differential fuzzing of tagged multi-series groups across orders and tolerances."""
    iters = max(25, _fuzz_iters() // 2)
    rng = np.random.default_rng(_fuzz_seed() + 3)
    orders: tuple[str, ...] = ("shape", "tag", "input")

    for i in range(iters):
        num_series = int(rng.integers(1, 7))
        unit = str(rng.choice(["s", "ms", "us", "ns"]))
        inputs: dict[str, signewton.codec.SeriesInput] = {}
        for s in range(num_series):
            tag = f"U{s % 3}.T{s}"
            n_blocks = int(rng.integers(0, 4))
            blk_sizes = [
                0 if rng.random() < 0.25 else int(rng.integers(1, 60))
                for _ in range(n_blocks)
            ]
            blocks = [_gen_block(rng, sz) for sz in blk_sizes]
            vals = np.concatenate(blocks) if blocks else np.empty(0, dtype=np.float64)
            t = _gen_times(rng, vals.size).view(np.int64).view(f"datetime64[{unit}]")
            tol = (
                0.0
                if rng.random() < 0.7
                else float(rng.choice([1e-4, 0.01, 0.05, 0.5]))
            )
            inputs[tag] = signewton.codec.SeriesInput(
                vals, t, blk_sizes, absolute_tolerance=tol
            )
        params, _, effort = _gen_params(rng, allow_time_error=True)
        order = orders[i % len(orders)]
        enc = signewton.codec.encode_tagged(
            inputs,
            params,
            effort=effort,
            order=order,  # type: ignore[arg-type]
        )
        _assert_decode_matches_reference(enc.payload, f"tagged iter={i} order={order}")
        dec = signewton.codec.decode_group(enc.payload)
        ref = ref_decode_group(enc.payload)
        assert dec.series() == ref.series()
        # Every series in a tagged group must decode bit-for-bit like encoding it alone.
        split = dec.series()
        for tag, item in inputs.items():
            assert item.block_sizes is not None
            alone_enc = signewton.codec.encode_blocks(
                item.values,
                item.block_sizes,
                params,
                times=item.times,
                absolute_tolerance=item.absolute_tolerance,
                effort=effort,
            )
            alone_dec = signewton.codec.decode_group(alone_enc.payload)
            _assert_values_bit_identical(
                split[tag].values,
                alone_dec.values,
                f"tagged-vs-alone iter={i} order={order} tag={tag}",
            )
            assert split[tag].times is not None and alone_dec.times is not None
            np.testing.assert_array_equal(split[tag].times, alone_dec.times)


def _patch_time_column(
    body: bytearray, column: int, num_blocks: int, block: int, value: int
) -> None:
    """Writes a uint64 into a byte-planed time column (§2): starts at 17, steps at 25 and
    reference quotients at 33 bytes per block; byte k of block b at col + k * blocks + b."""
    for k in range(8):
        body[column * num_blocks + k * num_blocks + block] = (value >> (8 * k)) & 0xFF


def _time_corruptions() -> list[tuple[str, bytes, bool]]:
    """(name, payload, splice_must_reject) for time metadata the decoder must reject: a regular
    block whose last tick overflows int64 (even i128, for step and ref both maxed), a negative
    step, a group_time_step that overflows a step, and an irregular block whose reference
    quotient overflows. Splicing (upsert, concat) must reject the regular-block cases: it reads
    those fields itself (it once overflowed i128 there, carrying corrupt blocks over)."""
    start = np.datetime64("2026-01-01", "ms")
    regular = signewton.codec.encode_blocks(
        np.arange(40.0), [20, 20], times=start + np.arange(40) * np.timedelta64(1, "ms")
    ).payload
    stepped = signewton.codec.encode_blocks(
        np.arange(40.0),
        [20, 20],
        times=start + np.arange(40) * np.timedelta64(10, "ms"),
    ).payload
    jitter = np.cumsum(np.r_[0, np.random.default_rng(0).integers(1, 4, 39)])
    irregular = signewton.codec.encode_blocks(
        np.arange(40.0), [20, 20], times=start + jitter * np.timedelta64(1, "ms")
    ).payload
    out = []

    def patched(payload, edits, name, splice_must_reject):
        hdr, body = _decompressed_group(payload)
        buf = bytearray(body)
        for column, block, value in edits:
            if column == "trailer":
                buf[-8:] = value.to_bytes(8, "little")
            else:
                _patch_time_column(buf, column, 2, block, value)
        out.append((name, hdr + _CCTX.compress(bytes(buf)), splice_must_reject))

    i64_max, u64_max = 2**63 - 1, 2**64 - 1
    patched(regular, [(25, 1, i64_max), (33, 1, u64_max)], "step and ref maxed", True)
    patched(regular, [(25, 1, i64_max)], "step maxed", True)
    patched(regular, [(25, 1, u64_max)], "negative step", True)
    patched(stepped, [("trailer", 0, 2**62)], "group_time_step overflow", True)
    patched(irregular, [(33, 1, 2**62)], "irregular ref overflow", False)
    return out


def test_corrupt_time_metadata_is_rejected_everywhere():
    for name, payload, splice_must_reject in _time_corruptions():
        rs_kind, rs_res = _run_decode(signewton.codec.decode_group, payload)
        ref_kind, ref_res = _run_decode(ref_decode_group, payload)
        assert (rs_kind, ref_kind) == ("ValueError", "ValueError"), (
            name,
            rs_res,
            ref_res,
        )
        # The upsert touches block 0 only.
        new_t = np.array(["2026-01-01T00:00:00.005"], dtype="datetime64[ms]")
        for op in ("upsert", "concat"):
            try:
                if op == "upsert":
                    out = signewton.codec.upsert(payload, [1.5], new_t).payload
                else:
                    out = signewton.codec.concat([payload])
            except ValueError:
                continue
            assert not splice_must_reject, f"{name}: {op} accepted a corrupt group"
            # Carried over verbatim, the corruption must still be caught on decode.
            assert _run_decode(signewton.codec.decode_group, out)[0] == "ValueError", (
                name,
                op,
            )
