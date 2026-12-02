# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Garry Boyer
"""signewton.codec (the package at the repo root) wrapped for the experiments: the block group codec adapter, the
B sweep over four versions (continuous and discretized data), and the noise-floor score used by the
report. Single thread; µs per 1000-sample block, best of 3. A block group is one signewton.codec block group per minute and
decodes from its own bytes (header, per-block anchors, zstd frame); errors are % of the block's range.
"""

import time

import signewton.codec
import numpy as np
import zstandard
from signewton.codec import Params, _format, _reference_decoder

from tslab.common.datasets import DISCRETE, load, load_discrete


class FluxCodec:
    """signewton-<bits>[-f<f>]: a minute (blocks X[nb, n]) as one real signewton.codec block group, nothing added.
    Quantize on a power-of-two step (a decimal 10^p grid if the data sits on one), delta order
    0/1/2/3 by variance, residuals mod 2^16 -> zigzag -> 16 bit planes or 2 byte planes (whichever
    Params.effort decides) -> zstd; with f, the step
    is at most f * sigma on blocks that look like white noise. `params` overrides bits / noise_f."""

    def __init__(self, bits=16, noise_f=None, params=None, effort=signewton.codec.DEFAULT_EFFORT):
        self.params = params or Params(max_quantize_bits=bits, noise_floor_sigma=noise_f or 0)
        self.effort = effort
        self.name = f"signewton-{bits}" + (f"-f{noise_f:g}" if noise_f else "")
        self.label = (f"signewton.codec, B = {bits}: power-of-two or decimal step, delta order 0/1/2/3, bit or byte planes, zstd"
                      + (f", noise floor f = {noise_f:g}" if noise_f else ""))

    def group(self, X):
        return signewton.codec.encode_group(
            np.ascontiguousarray(X).ravel(),
            self.params,
            block_len=X.shape[1],
            effort=self.effort,
        ).payload

    def encode_group(self, X):
        group = self.group(X)
        parsed = _reference_decoder.decode_detailed(group)
        infos = [
            {
                "order": int(f & _format.BLOCK_FLAG_ORDER),
                "decimal": bool(f & _format.BLOCK_FLAG_DECIMAL),
                "special": bool(f & _format.BLOCK_FLAG_SAMPLE_CODES),
                "param": int(p),
                "scale": (
                    (int(s) & _format.SCALE_MASK, int(s) >> _format.SCALE_SHIFT)
                    if f & _format.BLOCK_FLAG_SCALED
                    else None
                ),
            }
            for f, p, s in zip(parsed.flags, parsed.exponents, parsed.scales)
        ]
        return group, infos

    def decode_group(self, data, nb, n):
        return signewton.codec.decode_group(data).values.reshape(nb, n)


FLUX_CODECS = [FluxCodec(b) for b in (10, 12, 16)] + [FluxCodec(16, f) for f in (0.01, 0.03, 0.1, 0.25, 0.5, 1.0)]


def best_of(f, reps=3):
    best, out = np.inf, None
    for _ in range(reps):
        t0 = time.perf_counter()
        out = f()
        best = min(best, time.perf_counter() - t0)
    return best, out


def run(codec, mins):
    X0 = mins[0][1]
    codec.decode_group(codec.group(X0), *X0.shape)  # compile / warm up
    te, encs = best_of(lambda: [codec.group(m[1]) for m in mins])
    td, outs = best_of(lambda: [codec.decode_group(e, *m[1].shape) for e, m in zip(encs, mins)])
    nblocks = sum(len(m[1]) for m in mins)
    rmse, maxerr, same = [], [], 0
    for m, Y in zip(mins, outs):
        X, lo, hi = m[1], m[2], m[3]
        fs = np.where(hi > lo, hi - lo, 1.0)
        rmse.extend(np.sqrt(np.mean((Y - X) ** 2, axis=1)) / fs)
        maxerr.extend(np.abs(Y - X).max(axis=1) / fs)
        same += np.count_nonzero(Y == X)
    return {"bps": 8 * sum(map(len, encs)) / (nblocks * 1000), "rmse_med": 100 * np.median(rmse),
            "rmse_max": 100 * max(rmse), "maxerr_max": 100 * max(maxerr), "exact": same / (nblocks * 1000),
            "enc": 1e6 * te / nblocks, "dec": 1e6 * td / nblocks}


def _best_order_residuals(q):
    """Selects fixed polynomial predictor order 0..3 by residual energy and returns (order, int16 residuals)."""
    candidates = [q]
    for _ in range(3):
        prev = candidates[-1]
        candidates.append(np.diff(prev, prepend=0))
    best_order = 0
    best_resid = candidates[0].astype(np.int16)
    best_cost = float(np.sum(best_resid.astype(np.float64) ** 2))
    for order in range(1, 4):
        r = candidates[order].astype(np.int16)
        cost = float(np.sum(r.astype(np.float64) ** 2))
        if cost < best_cost:
            best_order, best_resid, best_cost = order, r, cost
    return best_order, best_resid


def ideal_quantum(mins):
    """Lossless reference for discretized data: the same pipeline (orders 0-3 over the whole block,
    bit planes, zstd-3, block minima as anchors) with step = the data's quantum, told in advance."""
    zc = zstandard.ZstdCompressor(level=3, write_checksum=False)
    total, nblocks = 0, 0
    for _, X, lo, hi, qt in mins:
        nb, n = X.shape
        head = np.empty(nb, np.uint8)
        resid = np.empty((nb, n), np.int16)
        for b in range(nb):
            q = np.rint((X[b] - lo[b]) / qt).astype(np.int32)
            head[b], resid[b] = _best_order_residuals(q)
        # Zigzag int16 -> uint16 and transpose into 16 LSB-first bit planes (8 samples/byte).
        r32 = resid.astype(np.int32)
        u = ((r32 << 1) ^ (r32 >> 15)) & 0xFFFF
        pad = (-n) % 8
        if pad:
            u = np.pad(u, ((0, 0), (0, pad)))
        planes = np.concatenate(
            [np.packbits(((u >> j) & 1).astype(np.uint8), axis=1, bitorder="little").ravel() for j in range(16)]
        )
        # Byte-planed metadata columns (17 bytes/block: flags, sizes, exponents, scales, anchors).
        sizes = np.full(nb, n, np.uint16).view(np.uint8).reshape(nb, 2).T.ravel()
        exponents = np.zeros(2 * nb, np.uint8)
        scales = np.zeros(4 * nb, np.uint8)
        anchors = np.ascontiguousarray(lo, np.float64).view(np.uint8).reshape(nb, 8).T.ravel()
        body = np.concatenate([head, sizes, exponents, scales, anchors, planes])
        total += len(zc.compress(body))
        nblocks += nb
    return 8 * total / (nblocks * 1000)


# No noise floor here (it has its own sweep: noise_score / the report's noise section).
VERSIONS = [("order 1, power-of-two only", dict(diff_orders={1}, grids="binary")),
            ("order 1, decimal detect", dict(diff_orders={1})),
            ("order 0-3, power-of-two only", dict(grids="binary")),
            ("order 0-3, decimal detect", dict())]
SWEEP_BITS = range(9, 17)


def sweep(mins=None, dmins=None):
    """The four versions at B = 9..16 on continuous and discretized data."""
    mins = load() if mins is None else mins
    dmins = load_discrete() if dmins is None else dmins
    res = {}
    for label, kw in VERSIONS:
        for B in SWEEP_BITS:
            c = FluxCodec(params=Params(max_quantize_bits=B, noise_floor_sigma=0, **kw))
            rc, rd = run(c, mins), run(c, dmins)
            if B == 16:
                rd["per_signal"] = {name: run(c, [m for m in dmins if m[0] == name])["bps"] for name, _, _ in DISCRETE}
            res[label, B] = (rc, rd)
    ideal = {name: ideal_quantum([m for m in dmins if m[0] == name]) for name, _, _ in DISCRETE}
    return res, ideal


def noise_score(codec, mins):
    """Block group codec on noisy_sets() minutes: bits/sample and median RMS error against the input and
    the clean signal (groups of the true noise sigma), worst max error (% of range)."""
    bits = 0
    e_in, e_clean, e_max = [], [], []
    for X, lo, hi, C, s in mins:
        data = codec.encode_group(X)[0]
        Y = codec.decode_group(data, *X.shape)
        bits += 8 * len(data)
        e_in.append(np.sqrt(np.mean((Y - X) ** 2, axis=1)) / s)
        e_clean.append(np.sqrt(np.mean((Y - C) ** 2, axis=1)) / s)
        e_max.append(np.abs(Y - X).max(axis=1) / (hi - lo))
    nb = 60 * len(mins)
    return {"bps": bits / (nb * 1000), "in": np.median(np.concatenate(e_in)),
            "clean": np.median(np.concatenate(e_clean)), "max": 100 * np.max(np.concatenate(e_max))}
