import os, sys, time
import numpy as np
sys.path.insert(0, "experimental/value")
import fluxcode
from fluxcode import Params
from corpus import corpus
data = corpus()
best = []
for rep in range(5):
    t0 = time.perf_counter()
    for _s, name, x, bl, bpg in data:
        fluxcode.encode(x, Params(), block_len=bl, blocks_per_group=bpg)
    best.append(time.perf_counter() - t0)
rng = np.random.default_rng(12)
nbytes = 0; errs = []
for case in range(3000):
    n = int(rng.integers(32, 1000))
    x = rng.uniform(-1, 1, n) * 10 ** rng.uniform(-2, 2)
    k = int(rng.integers(1, max(2, n // 16)))
    x[rng.choice(n, k, replace=False)] = rng.choice([-1, 1]) * float(rng.choice([20, 100, 400, 1e4])) * np.abs(x).max()
    r = fluxcode.encode_blocks(x, [n], Params())
    nbytes += len(r.payload)
    d = fluxcode.decode_group(r.payload).values
    bulk = np.abs(x) <= np.quantile(np.abs(x), 0.9)
    errs.append(np.sqrt(np.mean((d - x)[bulk] ** 2)) / np.std(x[bulk]))
print(f"trigger={os.environ.get('FX_TRIGGER','0.05')}: corpus encode best {min(best):.3f}s | stress (default params) bytes {nbytes} bulk RMSE/sd mean {np.mean(errs):.2e} max {np.max(errs):.2e}")
