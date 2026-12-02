"""Experiment 4: can a data-anchored scaled lattice random-walk? Grid data (thirds, ADC counts,
cents) in one block; every cycle upserts new samples a fixed fraction c of the planned
power-of-two step 2^e off the lattice (same sign each time, the worst case for accumulation),
inside the block's time span, so the block is refit each cycle. Drift of the original samples
is reported in units of 2^e (the rational search moves samples at most 2^e/4 per fit)."""

import sys

import numpy as np

import signewton.codec
from signewton.codec import Params
from signewton.codec import _verify_decode as vd

N, SP, CYCLES = 200, 1000, 150
rng = np.random.default_rng(4)
worst = {}
for case in range(int(sys.argv[1]) if len(sys.argv) > 1 else 40):
    step = float(rng.choice([1 / 3, 10 / 4095, 0.01, 1 / 7, 0.3]))
    x0 = np.round(np.cumsum(rng.normal(size=N)) * 3 / step) * step + 100 * step
    c = float(rng.choice([0.1, 0.2, 0.24, 0.3, -0.2]))
    mb = int(rng.choice([4, 6, 8]))
    p = Params(noise_floor_sigma=0, min_quantize_bits=mb)
    t0 = np.arange(N, dtype=np.int64) * SP
    g = signewton.codec.encode_blocks(x0, [N], p, times=t0, time_unit="ms").payload
    e = vd.decode(g)
    used = set(t0.tolist())
    drift = []
    for cyc in range(CYCLES):
        d = vd.decode(g)
        # planned power-of-two step of the current block ~ step of a 16-bit grid over its range
        two_e = 2.0 ** np.floor(np.log2(np.ptp(d.values) / 2**16 * 2))
        tt = np.array(sorted(set((rng.integers(0, N * SP, 3)).tolist()) - used), np.int64)
        used |= set(tt.tolist())
        base = rng.choice(x0, len(tt))
        g = signewton.codec.upsert(g, base + c * two_e * (cyc + 1) ** 0, tt, p, block_sizing=4 * N, time_unit="ms").payload
        d = vd.decode(g)
        cur = d.values[np.searchsorted(d.ticks, t0)]
        drift.append(np.max(np.abs(cur - x0)) / two_e)
    drift = np.array(drift)
    key = (round(step, 4), c)
    worst[key] = max(worst.get(key, (0, 0, 0))[0], drift.max()), drift[10], drift[-1]
    if case < 6:
        print(f"step {step:.4g} c {c:+.2f} min_bits {mb}: drift/2^e after 1 {drift[0]:.2f}, 10 {drift[9]:.2f}, 50 {drift[49]:.2f}, 150 {drift[-1]:.2f}; flags {vd.decode(g).flags}")
print("worst drift/2^e over all:", max(v[0] for v in worst.values()))
