"""How often re-encoding moves decoded data on the realistic corpus, per block, by cause."""

import collections
import sys

import numpy as np

sys.path.insert(0, "value")
from corpus import corpus  # noqa: E402

import signewton.codec  # noqa: E402
from signewton.codec import Params  # noqa: E402
from signewton.codec import _verify_decode as vd  # noqa: E402

SETTINGS = {
    "default": (Params(), 0.0),
    "f=0.5": (Params(noise_floor_sigma=0.5), 0.0),
    "f=1": (Params(noise_floor_sigma=1.0), 0.0),
    "min6max12": (Params(max_quantize_bits=12), 0.0),
    "no floor": (Params(noise_floor_sigma=0), 0.0),
}


def classify(a, b, n):
    if a.escaped.any() != b.escaped.any() or not np.array_equal(a.escaped_samples, b.escaped_samples):
        return "escape"
    grid = lambda d: (int(d.flags[0]) & 0x44, int(d.exponents[0]), int(d.scales[0]))
    ga, gb = grid(a), grid(b)
    if (ga[0] or gb[0]) and ga != gb:
        return "grid"
    if ga[1] != gb[1]:
        return "pow2 step" + (" (floor-size block)" if n >= 128 else "")
    return "other"


res = collections.defaultdict(collections.Counter)
blocks = collections.Counter()
for _set, name, x, block_len, _bpg in corpus():
    for sname, (p, tol) in SETTINGS.items():
        for start in range(0, min(len(x), 60 * block_len), block_len):
            blk = x[start:start + block_len]
            r = signewton.codec.encode_blocks(blk, [len(blk)], p, absolute_tolerance=tol)
            a = vd.decode(r.payload)
            r2 = signewton.codec.encode_blocks(a.values, [len(blk)], p, absolute_tolerance=tol)
            b = vd.decode(r2.payload)
            blocks[sname] += 1
            same = np.array_equal(a.values, b.values, equal_nan=True)
            if not same:
                res[sname][classify(a, b, len(blk))] += 1
for sname in SETTINGS:
    tot = sum(res[sname].values())
    print(f"{sname:10s} blocks {blocks[sname]:6d} moved {tot:4d} ({tot / blocks[sname]:.3%}) {dict(res[sname])}")
