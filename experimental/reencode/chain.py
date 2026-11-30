"""Experiment 1: plain re-encode chains. For each case, x0 -> d1 -> ... -> d30, and report the
worst drift |d_k - x0| relative to x0's guaranteed bound, the first-encode error, and whether the
chain settles (d_k == d_{k-1}) or keeps moving."""

import collections
import sys

import numpy as np

from common import bound, families, roundtrip

K = 30
cases = int(sys.argv[1]) if len(sys.argv) > 1 else 3000
rng = np.random.default_rng(1)
stats = collections.defaultdict(list)
for case in range(cases):
    for fam, x, p, tol in families(rng):
        b = bound(x, p, tol)
        d, _ = roundtrip(x, p, tol)
        e1 = np.max(np.abs(d - x))
        drifts, settled = [e1], None
        prev = d
        for k in range(2, K + 1):
            d, _ = roundtrip(prev, p, tol)
            drifts.append(np.max(np.abs(d - x)))
            if settled is None and np.array_equal(d, prev):
                settled = k - 1
                break
            prev = d
        stats[fam].append((e1 / b if b else 0, max(drifts) / b if b else 0,
                           max(drifts) / e1 if e1 else (0 if max(drifts) == 0 else np.inf),
                           settled if settled is not None else K))
for fam, rows in stats.items():
    a = np.array(rows, dtype=float)
    moved = a[:, 3] > 1
    print(f"{fam:9s} n={len(a)} moved={moved.mean():.2%} "
          f"settle<=2:{(a[:,3]<=2).mean():.2%} never(30):{(a[:,3]>=K).mean():.2%} | "
          f"drift/bound max {a[:,1].max():.3f} p99.9 {np.quantile(a[:,1],0.999):.3f} | "
          f"drift/e1 among moved: max {a[moved,2].max() if moved.any() else 0:.1f} "
          f"median {np.median(a[moved,2]) if moved.any() else 0:.2f}")
