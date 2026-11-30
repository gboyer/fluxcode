"""Escape pre-filter width: fixed-point escape flips on outlier stress blocks, and fresh corpus
bytes / max error, for each FX_TRIGGER (default 0.05). Run once per value."""

import os
import sys

import numpy as np

sys.path.insert(0, "experimental/value")
import fluxcode  # noqa: E402
from fluxcode import Params  # noqa: E402

rng = np.random.default_rng(11)
flips = moved = 0
for case in range(6000):
    n = int(rng.integers(32, 1000))
    x = rng.uniform(-1, 1, n) * 10 ** rng.uniform(-2, 2)
    k = int(rng.integers(1, max(2, n // 16)))
    x[rng.choice(n, k, replace=False)] = rng.choice([-1, 1]) * float(rng.choice([20, 100, 400, 1e4])) * np.abs(x).max()
    mb = int(rng.choice([2, 3, 4, 6]))
    p = Params(min_quantize_bits=mb, max_quantize_bits=max(mb, int(rng.choice([4, 8, 16]))), noise_floor_sigma=float(rng.choice([0, 0.25])))
    d = fluxcode.decode_group(fluxcode.encode_blocks(x, [n], p).payload).values
    d2 = fluxcode.decode_group(fluxcode.encode_blocks(d, [n], p).payload).values
    moved += not np.array_equal(d, d2)
print(f"trigger={os.environ.get('FX_TRIGGER', '0.05')}: stress blocks moved on re-encode {moved}/6000", flush=True)
from corpus import corpus  # noqa: E402
tot = 0
err = []
for _s, name, x, bl, bpg in corpus():
    r = fluxcode.encode(x, Params(), block_len=bl, blocks_per_group=bpg)
    tot += sum(len(g.payload) for g in r.groups)
print(f"   corpus bytes {tot}")
