"""Floor guard margin sweep: power-of-two step changes on re-encode of noisy blocks (with and
without outliers, f 0.25-2), and fresh changes: noisy integer counts whose stored step differs
from the default margin's."""

import os
import sys

import numpy as np

import fluxcode
from fluxcode import Params
from fluxcode import _verify_decode as vd

rng = np.random.default_rng(13)
moved = 0
N = int(sys.argv[1])
for case in range(N):
    n = int(rng.integers(128, 1200))
    f = float(rng.choice([0.25, 0.5, 1.0, 2.0]))
    x = rng.normal(size=n) * 10 ** rng.uniform(-3, 3) + (np.sin(np.arange(n) / 60) * 3 if case % 3 == 0 else 0)
    if case % 2:
        x[rng.integers(0, n, int(rng.integers(1, 6)))] = float(rng.choice([50, 200, 1e4])) * x.std()
    p = Params(noise_floor_sigma=f)
    a = vd.decode(fluxcode.encode_blocks(x, [n], p).payload)
    b = vd.decode(fluxcode.encode_blocks(a.values, [n], p).payload)
    if a.exponents[0] != b.exponents[0] and not (a.flags[0] | b.flags[0]) & 0x44 and np.array_equal(a.escaped_samples, b.escaped_samples):
        moved += 1
fresh = []
for case in range(3000):
    sigma = float(rng.uniform(2, 200))
    x = np.round(rng.normal(size=1000) * sigma + 1000 * np.sin(np.arange(1000) / 50))
    r = fluxcode.encode_blocks(x, [1000], Params())
    fresh.append((len(r.payload), int(vd.decode(r.payload).exponents[0])))
np.save(f"/private/tmp/claude-502/-Users-garryboyer-fluxcode/66b9866b-7c9f-4e1e-bfd1-17924650e25c/scratchpad/fresh_{os.environ.get('FX_MARGIN','1.02')}.npy", np.array(fresh))
print(f"margin {os.environ.get('FX_MARGIN', '1.02')}: floor step changed on re-encode {moved}/{N}", flush=True)
