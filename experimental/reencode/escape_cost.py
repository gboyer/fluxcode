"""Encode time (best of 7) and output for the corpus and an outlier stress set, for the current
build. Prints one line; run once per build."""

import sys
import time

import numpy as np

sys.path.insert(0, "experimental/value")
import fluxcode  # noqa: E402
from fluxcode import Params  # noqa: E402
from corpus import corpus  # noqa: E402

label = sys.argv[1]
data = corpus()
rng = np.random.default_rng(12)
stress = []
for case in range(3000):
    n = 1000
    x = rng.normal(size=n) * 10 ** rng.uniform(-2, 2)
    k = int(rng.integers(1, 64))
    x[rng.choice(n, k, replace=False)] += rng.choice([-1, 1], k) * float(rng.choice([20, 100, 1e4])) * x.std()
    stress.append(x)
stress = np.concatenate(stress)
nblocks = sum(len(x) // bl + bool(len(x) % bl) for _s, _n, x, bl, _b in data)


def timed(fn):
    best = np.inf
    for _ in range(7):
        t0 = time.perf_counter()
        out = fn()
        best = min(best, time.perf_counter() - t0)
    return best, out


tc, rc = timed(lambda: [fluxcode.encode(x, Params(), block_len=bl, blocks_per_group=bpg) for _s, _n, x, bl, bpg in data])
ts, rs = timed(lambda: fluxcode.encode(stress, Params(), block_len=1000, blocks_per_group=60))
dec = np.concatenate([fluxcode.decode_group(g.payload).values for g in rs.groups])
np.save(f"/private/tmp/claude-502/-Users-garryboyer-fluxcode/66b9866b-7c9f-4e1e-bfd1-17924650e25c/scratchpad/stress_{label}.npy", dec)
cb = sum(len(g.payload) for r in rc for g in r.groups)
sb = sum(len(g.payload) for g in rs.groups)
print(f"{label}: corpus {tc / nblocks * 1e6:.2f} us/block, {cb} B | stress {ts / 3000 * 1e6:.2f} us/block, {sb} B")
