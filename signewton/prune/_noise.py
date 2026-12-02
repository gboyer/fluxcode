# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Garry Boyer
"""White-noise level estimation for signewton.prune's RMSE noise floor.

Delegates directly to ``signewton.codec``'s Rust noise estimator (``signewton_rs.estimate_noise``)
so ``signewton.codec`` and ``signewton.prune`` share one implementation:

- Regular-cadence series use 12th-order differences with lag-1/lag-2/long-lag whiteness
  gating, lower-subband anti-alias fallback, and a first-difference step cap.
- Irregular-timestamp series are gated by the 90% single-scan cadence check (rejecting
  value-selected archives such as swinging door or deadband) and, when a cadence exists,
  use normalized second divided differences with lag-1 whiteness gating.
"""

import numpy as np

from signewton.codec._compress import _rust

TICKS = float(1 << 52)
"""Times from 0 to 1 as int64 ticks for irregular cadence detection (interval ratios to 2^-52)."""


def noise(tau: np.ndarray, y: np.ndarray) -> float:
    """White-noise σ of ``y`` at float offsets ``tau`` (non-decreasing, last positive), or 0.0."""
    n = len(y)
    if n < 128 or len(tau) != n or tau[-1] <= 0.0:
        return 0.0

    y_arr = np.ascontiguousarray(y, dtype=np.float64)
    dt = np.diff(tau)
    med_dt = float(np.median(dt))
    if med_dt > 0.0 and bool(np.all(np.abs(dt - med_dt) <= 1e-3 * med_dt)):
        ticks: np.ndarray | None = None
    else:
        ticks = np.ascontiguousarray(np.round(tau * (TICKS / tau[-1])), dtype=np.int64)

    sigma, rho_share = _rust.estimate_noise(y_arr, ticks)
    if rho_share > _rust.NOISE_GATE and sigma > 0.0:
        return float(sigma)
    return 0.0
