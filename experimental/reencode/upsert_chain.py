"""Experiment 2: upsert chains. A 600-sample timed series in blocks of 200; each cycle upserts
1-5 new samples (same process) at free ticks inside one random block, re-encoding it with its
original samples. Tracks each original sample's drift from its original value against its
original block's bound (B0) and its current block's bound (Bnow)."""

import collections
import sys

import numpy as np

import signewton.codec
from signewton.codec import _verify_decode as vd
from signewton.codec._verify_values import _grid_bounds
from common import bound, families

N, BL, CYCLES, SP = 600, 200, 60, 1024


def blocks_of(values, sizes):
    off = np.r_[0, np.cumsum(sizes)]
    return [(off[i], off[i + 1]) for i in range(len(sizes))]


def run(x0, p, tol, rng, gen_new):
    ticks0 = np.arange(N, dtype=np.int64) * SP
    sizes0 = [BL] * (N // BL)
    g = signewton.codec.encode_blocks(x0, sizes0, p, times=ticks0, time_unit="ms", absolute_tolerance=tol).payload
    b0 = np.concatenate([np.full(BL, bound(x0[a:z], p, tol)) for a, z in blocks_of(x0, sizes0)])
    used = set(ticks0.tolist())
    hist_b0, hist_bn = [], []
    run.moves = 0
    prev_cur = None
    d0 = vd.decode(g)
    st0 = 2 * _grid_bounds(d0)
    st0 = np.where((d0.flags & 0x04) & ~d0.flags & 0x40, st0 * 2, st0)
    full0 = np.array([np.ptp(x0[a:z]) / 2.0 ** (p.max_quantize_bits - 1) for a, z in blocks_of(x0, sizes0)])
    bmax = np.concatenate([np.where(d0.escaped_samples[a:z], max(st0[i], full0[i]), st0[i])
                           for i, (a, z) in enumerate(blocks_of(x0, sizes0))])
    for c in range(CYCLES):
        blk = int(rng.integers(0, N // BL))
        m = int(rng.integers(1, 6))
        cand = blk * BL * SP + rng.integers(1, BL * SP - 1, m)
        cand = np.array(sorted(set(cand.tolist()) - used), dtype=np.int64)
        used |= set(cand.tolist())
        g = signewton.codec.upsert(g, gen_new(len(cand)), cand, p, block_sizing=BL, time_unit="ms",
                            absolute_tolerance=tol).payload
        d = signewton.codec.decode_group(g)
        dd = vd.decode(g)
        steps = 2 * _grid_bounds(dd)  # half step (quarter for unscaled decimal) x 2
        steps = np.where((dd.flags & 0x04) & ~dd.flags & 0x40, steps * 2, steps)
        t = d.times.view(np.int64)
        pos = np.searchsorted(t, ticks0)
        cur = d.values[pos]
        err = np.abs(cur - x0)
        if prev_cur is not None and not np.array_equal(prev_cur, cur):
            run.moves += 1
        prev_cur = cur
        for i, (a, z) in enumerate(blocks_of(d.values, d.block_sizes)):
            sel = (pos >= a) & (pos < z)
            esc = dd.escaped_samples[pos[sel]]
            # an escaped sample is rounded on the full range's max_quantize_bits step
            full = np.ptp(d.values[a:z][np.isfinite(d.values[a:z])]) / 2.0 ** (p.max_quantize_bits - 1) if z > a else 0
            bmax[sel] = np.maximum(bmax[sel], np.where(esc, max(steps[i], full), steps[i]))
        with np.errstate(divide="ignore", invalid="ignore"):
            hist_b0.append(np.nanmax(np.where(b0 > 0, err / b0, 0)))
            hist_bn.append(np.nanmax(np.where(bmax > 0, err / bmax, 0)))
    return np.array(hist_b0), np.array(hist_bn)


cases = int(sys.argv[1]) if len(sys.argv) > 1 else 200
rng = np.random.default_rng(2)
out = collections.defaultdict(list)
for case in range(cases):
    for fam, x, p, tol in families(rng):
        x = np.resize(x, N)  # repeat to 600 samples
        scale = np.std(x) or 1.0
        mu = np.mean(x)
        def gen_new(k, fam=fam, x=x):
            return rng.choice(x, k) + rng.normal(size=k) * 0.1 * scale
        h0, hn = run(x, p, tol, rng, gen_new)
        out[fam].append((hn[0], hn[9], hn[-1], hn.max(), h0.max(), run.moves))
for fam, rows in out.items():
    a = np.array(rows)
    grow = a[:, 2] / np.maximum(a[:, 1], 1e-300)
    print(f"{fam:9s} n={len(a)} drift/coarsest step: 1 cycle max {a[:,0].max():.2f} | 10: {a[:,1].max():.2f} "
          f"| 60: max {a[:,2].max():.2f} p99 {np.quantile(a[:,2],0.99):.2f} median {np.median(a[:,2]):.2f}"
          f" | grew >1.5x 10->60: {(grow>1.5).mean():.1%} | cycles moving originals: mean {a[:,5].mean():.2f}/59, max {a[:,5].max():.0f}")
