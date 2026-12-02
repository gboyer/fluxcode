"""Experiment 3: adversarial toggles. One 200-sample block; each odd cycle upserts a perturbing
sample set, each even cycle deletes it again, so the block returns to its original contents.
Any growth of the original samples' drift over 200 cycles is accumulation."""

import collections
import sys

import numpy as np

import signewton.codec
from signewton.codec import Params
from common import bound

N, SP, CYCLES = 200, 1000, 200


def run(x0, p, tol, perturb):
    ticks0 = np.arange(N, dtype=np.int64) * SP
    g = signewton.codec.encode_blocks(x0, [N], p, times=ticks0, time_unit="ms", absolute_tolerance=tol).payload
    b0 = bound(x0, p, tol)
    hist = []
    prev = None
    changes = 0
    for c in range(CYCLES):
        vals, ts = perturb(c)
        if c % 2 == 0:
            g = signewton.codec.upsert(g, vals, ts, p, block_sizing=4 * N, time_unit="ms", absolute_tolerance=tol).payload
        else:
            g = signewton.codec.upsert(g, [], np.array([], np.int64), p, block_sizing=4 * N, time_unit="ms",
                                delete_ranges=np.stack([ts, ts + 1], 1), absolute_tolerance=tol).payload
        d = signewton.codec.decode_group(g)
        cur = d.values[np.searchsorted(d.times.view(np.int64), ticks0)]
        hist.append(np.max(np.abs(cur - x0)) / b0)
        if prev is not None and not np.array_equal(prev, cur):
            changes += 1
        prev = cur
    run.changes = changes
    return np.array(hist)


rng = np.random.default_rng(3)
cases = int(sys.argv[1]) if len(sys.argv) > 1 else 100
res = collections.defaultdict(list)
for case in range(cases):
    t = np.arange(N)
    sigma = 10 ** rng.uniform(-2, 2)
    mb = int(rng.choice([1, 2, 4, 6]))
    f = float(rng.choice([0.25, 0.5, 1.0, 2.0]))
    grids = str(rng.choice(["binary", "decimal", "rational"]))
    step = float(rng.choice([0.01, 1 / 3, 10 / 4095, 0.05]))
    signals = {
        "noise": (rng.normal(size=N) * sigma + 3 * sigma * np.sin(t / 20), Params(noise_floor_sigma=f, grids=grids, min_quantize_bits=mb), 0.0),
        "decimal": (np.round(np.cumsum(rng.normal(size=N)) / 0.01) * 0.01, Params(grids=grids, min_quantize_bits=mb), 0.0),
        "rational~": (np.round(np.cumsum(rng.normal(size=N)) / step) * step + rng.normal(size=N) * step * 0.05,
                      Params(grids="rational", min_quantize_bits=mb, noise_floor_sigma=0), 0.0),
        "tol": (np.cumsum(rng.normal(size=N)) * sigma, Params(grids=grids, min_quantize_bits=mb), float(rng.choice([0.1, 0.5, 2])) * sigma),
        "walk": (np.cumsum(rng.normal(size=N)) * sigma, Params(noise_floor_sigma=f, grids=grids, min_quantize_bits=mb), 0.0),
    }
    for fam, (x, p, tol) in signals.items():
        span = np.ptp(x) or 1.0
        toggles = {
            # widen the range (coarser step), then restore
            "range x" + str(k := float(rng.choice([0.5, 1.0, 2.0, 3.0]))): lambda c, k=k, x=x, span=span: (
                np.array([x.max() + k * span]), np.array([N // 3 * SP + 7], np.int64)),
            # an outlier inside the time span (escape candidate)
            "outlier": lambda c, x=x, span=span: (np.array([x.mean() + 50 * span]), np.array([N // 2 * SP + 3], np.int64)),
            # a burst of noise (noise estimate)
            "burst": lambda c, x=x, span=span: (x[:20] + rng.normal(size=20) * 0.2 * span, np.arange(20, dtype=np.int64) * SP + 5),
            # off-grid samples (grid evidence)
            "offgrid": lambda c, x=x: (x[:10] + 0.37 * (np.ptp(x) / N), np.arange(10, dtype=np.int64) * SP + 9),
        }
        for tname, pert in toggles.items():
            h = run(x, p, tol, pert)
            key = (fam, tname.split(" ")[0])
            res[key].append((h[:2].max(), h[:20].max(), h.max(), h[-1], run.changes))
print(f"{'family':10s} {'toggle':8s} {'n':>4s} {'cyc1-2':>7s} {'<=20':>7s} {'<=200':>7s} {'grew>1.2x after 20':>18s} {'cycles w/ change (mean)':>24s}")
for (fam, tname), rows in sorted(res.items()):
    a = np.array(rows)
    grew = (a[:, 2] > 1.2 * a[:, 1] + 1e-12).mean()
    print(f"{fam:10s} {tname:8s} {len(a):4d} {a[:,0].max():7.2f} {a[:,1].max():7.2f} {a[:,2].max():7.2f} {grew:18.1%} {a[:,4].mean():24.1f}")
