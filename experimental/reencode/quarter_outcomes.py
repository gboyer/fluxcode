"""For corpus and stress blocks: does the end-quarter check pass ('maybe'), and does the full
test then escape anything? (quarter build installed)"""
import sys
import numpy as np
sys.path.insert(0, "experimental/value")
import signewton.codec
from signewton.codec import Params
from signewton.codec import _verify_decode as vd
from corpus import corpus

def quarter(x):
    f = x[np.isfinite(x)]
    lo, hi = f.min(), f.max(); span = hi - lo
    lim = len(x) // 16
    return span > 0 and ((f < lo + 0.25 * span).sum() <= lim or (f > hi - 0.25 * span).sum() <= lim)

rng = np.random.default_rng(12)
sets = {"corpus": [], "stress": []}
for _s, name, x, bl, _b in corpus():
    sets["corpus"] += [x[i:i + bl] for i in range(0, len(x), bl)]
for case in range(3000):
    x = rng.normal(size=1000) * 10 ** rng.uniform(-2, 2)
    k = int(rng.integers(1, 64))
    x[rng.choice(1000, k, replace=False)] += rng.choice([-1, 1], k) * float(rng.choice([20, 100, 1e4])) * x.std()
    sets["stress"].append(x)
for name, blocks in sets.items():
    c = {"ruled out": 0, "maybe -> escaped": 0, "maybe -> not escaped": 0}
    for b in blocks:
        if b[np.isfinite(b)].size < 16:
            continue
        esc = vd.decode(signewton.codec.encode_blocks(b, [len(b)], Params()).payload).escaped_samples
        esc_finite = (esc & np.isfinite(b)).any()
        if not quarter(b):
            c["ruled out"] += 1; assert not esc_finite
        else:
            c["maybe -> escaped" if esc_finite else "maybe -> not escaped"] += 1
    tot = sum(c.values())
    print(name, {k: f"{v} ({v / tot:.1%})" for k, v in c.items()})
