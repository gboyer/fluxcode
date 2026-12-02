"""Upper bound on fresh-encode impact of an 'already on the finer grid' guard: the share of fresh
corpus blocks whose raw samples are exactly on 2^(e-1) (e = the power-of-two exponent chosen),
split by whether the noise floor set e."""

import collections
import sys

import numpy as np

sys.path.insert(0, "value")
from corpus import corpus  # noqa: E402

import signewton.codec  # noqa: E402
from signewton.codec import Params  # noqa: E402
from signewton.codec import _verify_decode as vd  # noqa: E402

c = collections.Counter()
for _s, name, x, bl, _b in corpus():
    for start in range(0, min(len(x), 60 * bl), bl):
        blk = x[start:start + bl]
        f = blk[np.isfinite(blk)]
        if f.size < 2 or np.ptp(f) == 0:
            continue
        d = vd.decode(signewton.codec.encode_blocks(blk, [len(blk)], Params()).payload)
        n0 = vd.decode(signewton.codec.encode_blocks(blk, [len(blk)], Params(noise_floor_sigma=0)).payload)
        if d.flags[0] & 0x44:
            c["decimal/scaled grid"] += 1
            continue
        e = int(d.exponents[0])
        floored = e > int(n0.exponents[0]) if not (n0.flags[0] & 0x44) else True
        on_finer = bool(np.all(np.ldexp(f, 1 - e) == np.floor(np.ldexp(f, 1 - e))))
        c[("floored" if floored else "not floored", "raw on 2^(e-1)" if on_finer else "off")] += 1
tot = sum(c.values())
for k, v in sorted(c.items(), key=str):
    print(f"{str(k):45s} {v:5d} {v / tot:7.2%}")
