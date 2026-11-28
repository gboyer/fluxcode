# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Garry Boyer
"""The per-block-group target's size estimate (bit-length-class entropy of the residuals)
against the actual bit-shuffled zstd-3 size, per signal type, B = 16 (min = max = 16, noise
floor off), and what the target then delivers.

    uv run python bench/estimate.py
"""

import numpy as np

# isort: split
import fluxcode
from fluxcode import Params, _reference_decoder
from tests._series import decode_series, encode_series
from tests._signals import DISCRETE, KINDS, discrete_minute, minute

B16 = Params(min_quantize_bits=16, noise_floor_sigma=0, effort=2)


def _estimate_residual_bits(u: np.ndarray) -> float:
    """Bit-length-class entropy of zigzagged uint16 residuals (docs/ENCODER.md §5.8)."""
    classes = np.zeros(u.shape[0], dtype=np.int64)
    nz = u > 0
    if np.any(nz):
        classes[nz] = np.floor(np.log2(u[nz].astype(np.float64))).astype(np.int64) + 1
    counts = np.bincount(classes, minlength=17)
    probs = counts[counts > 0] / float(u.shape[0])
    entropy = float(-np.sum(probs * np.log2(probs)))
    extra = float(np.mean(np.maximum(classes - 1, 0)))
    return entropy + extra


def _unpack_group_residuals(payload: bytes, block_len: int) -> np.ndarray:
    """Unpacks zigzagged uint16 residuals for a fixed-size untimed block group."""
    num_blocks, num_samples, byte_planes, _time_unit, _gts, body = (
        _reference_decoder._parse_header_and_decompress(payload)
    )
    meta_bytes = 17 * num_blocks
    if byte_planes:
        lo = np.frombuffer(body[meta_bytes : meta_bytes + num_samples], dtype=np.uint8)
        hi = np.frombuffer(
            body[meta_bytes + num_samples : meta_bytes + 2 * num_samples],
            dtype=np.uint8,
        )
        return (lo.astype(np.uint16) | (hi.astype(np.uint16) << 8)).reshape(
            num_blocks, block_len
        )
    plane_bytes = (block_len + 7) // 8
    stride = num_blocks * plane_bytes
    out = np.empty((num_blocks, block_len), dtype=np.uint16)
    for b in range(num_blocks):
        vals = _reference_decoder._unpack_bits(
            body, meta_bytes, stride, b * plane_bytes, block_len, 16
        )
        out[b] = vals
    return out


def estimate_and_actual(x, params):
    payload = fluxcode.encode_group(x, params, block_len=1000).payload
    residuals = _unpack_group_residuals(payload, 1000)
    est = float(np.mean([_estimate_residual_bits(r) for r in residuals]))
    return est, 8 * len(payload) / x.size


def main(minutes=5):
    sets = {k: [minute(k, 100 + j) for j in range(minutes)] for k in KINDS}
    sets.update(
        {
            n: [discrete_minute(n, 200 + j) for j in range(minutes)]
            for n, _, _ in DISCRETE
        }
    )
    targets = (6.0, 8.0, 10.0)
    print(
        "| signal | estimate | actual | "
        + " | ".join(
            f"target {t:g}: bits/sample, worst max err % range" for t in targets
        )
        + " |"
    )
    print("|---|---|---|" + "---|" * len(targets))
    for name, xs in sets.items():
        ea = np.array([estimate_and_actual(x, B16) for x in xs]).mean(0)
        cells = []
        for t in targets:
            p = Params(noise_floor_sigma=0, target_bits_per_sample=t)
            bits, worst = 0, 0.0
            for x in xs:
                groups, lo, hi, _ = encode_series(x, p)
                bits += 8 * sum(map(len, groups))
                err = np.abs(decode_series(groups) - x).reshape(-1, 1000).max(1)
                worst = max(worst, (err / np.where(hi > lo, hi - lo, 1)).max())
            cells.append(f"{bits / sum(map(len, xs)):.2f}, {100 * worst:.3f}")
        print(f"| {name} | {ea[0]:.2f} | {ea[1]:.2f} | " + " | ".join(cells) + " |")


if __name__ == "__main__":
    main()
