"""Shared signal families and metrics for the re-encode drift experiments."""

import numpy as np

import signewton.codec
from signewton.codec import Params


def bound(x: np.ndarray, params: Params, tol: float = 0.0) -> float:
    """The guaranteed max error of one block: max(range / (2^min - 1/2), tol)."""
    f = x[np.isfinite(x)]
    if f.size == 0:
        return 0.0
    return max((f.max() / 2 - f.min() / 2) * 2 / (2.0**params.min_quantize_bits - 0.5), tol)


def fine_bound(x: np.ndarray, params: Params, tol: float = 0.0) -> float:
    f = x[np.isfinite(x)]
    return max((f.max() / 2 - f.min() / 2) * 2 / (2.0**params.max_quantize_bits - 0.5), tol)


def roundtrip(x: np.ndarray, params: Params, tol: float = 0.0) -> tuple[np.ndarray, int]:
    r = signewton.codec.encode_blocks(x, [x.shape[0]], params, absolute_tolerance=tol)
    return signewton.codec.decode_group(r.payload).values, len(r.payload)


def families(rng: np.random.Generator):
    """(family, x, params, tol) cases, each a single block."""
    n = int(rng.choice([64, 200, 500, 1000]))
    t = np.arange(n)
    f = float(rng.choice([0.25, 0.5, 1.0, 2.0]))
    mb = int(rng.choice([1, 2, 3, 4, 6, 8]))
    grids = str(rng.choice(["binary", "decimal", "rational"]))
    noisy = rng.normal(size=n) * 10 ** rng.uniform(-3, 3)
    out = []
    # noise floor
    out.append(("noise", noisy + 5 * np.sin(t / 40), Params(noise_floor_sigma=f, grids=grids), 0.0))
    # noise + outliers
    y = noisy.copy()
    k = int(rng.integers(1, max(2, n // 15)))
    y[rng.integers(0, n, k)] = rng.choice([-1, 1]) * float(rng.choice([30, 100, 300, 1e4])) * noisy.std()
    out.append(("outliers", y, Params(noise_floor_sigma=f, grids=grids, min_quantize_bits=mb,
                max_quantize_bits=max(mb, int(rng.choice([4, 8, 16])))), 0.0))
    # decimal / rational with tolerance
    step = float(rng.choice([0.01, 1 / 3, 10 / 4095, 0.125, 0.05]))
    z = np.round(np.cumsum(rng.normal(size=n)) * 5 / step) * step + rng.normal(size=n) * step * float(rng.choice([0, 0.01, 0.3]))
    tol = float(rng.choice([0.0, 0.3, 0.7, 2.0])) * step
    out.append(("grid+tol", z, Params(grids=grids, noise_floor_sigma=float(rng.choice([0, 0.25]))), tol))
    # random walk / sine with min bits
    w = np.cumsum(rng.normal(size=n)) + 100
    out.append(("walk", w, Params(min_quantize_bits=mb, max_quantize_bits=max(mb, int(rng.choice([mb, 8, 16]))),
                noise_floor_sigma=f, grids=grids), 0.0))
    return out
