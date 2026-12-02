# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Garry Boyer
"""prune(): the points that carry a series' shape, read as straight lines between them, with
optional guards. rank() and Ranking are its steps, for experimental/; not part of the API."""

import datetime
import warnings
from dataclasses import dataclass, field
from typing import overload

import numpy as np
import numpy.typing as npt

from ._guard import errors_kernel, max_error_kernel
from ._noise import noise
from ._rank import rank_kernel, refine_kernel
from ._refit import refit_kernel

IntervalLike = float | np.timedelta64 | datetime.timedelta

ERROR_AT_A_TENTH = 0.001
"""The default exchange rate of error for points, error_per_point = ERROR_AT_A_TENTH / (n / 10) for n input
points: an RMSE of 0.1% of the range accepted at a tenth of the points (2.8e-6 for an hour of 1 s scans).
A rate, not a count: simple blocks stop well before n / 10 and complex ones go past (on the report's slow
process data, 1 h blocks of 1 s scans: 158 points per hour on average, median 78, the most 614). Scaled by
n, it keeps about as many points per hour in long blocks as in short ones, but fewer per hour at a slower
sampling rate (an hour of 10 s scans: 0.1-0.6x as many as of 1 s scans). Better: choose
error_per_point = (the RMSE you'd accept) / (at how many points)."""


def default_error_per_point(n: int) -> float:
    """error_per_point when none is given, for n input points: ERROR_AT_A_TENTH at a tenth of them."""
    return ERROR_AT_A_TENTH / (max(int(n), 1) / 10)


NOISE_MIN_POINTS = 128
"""max_error's warning that it is below the noise needs this many points for the noise estimate."""


@dataclass(frozen=True, eq=False)
class Pruned:
    """What prune() kept, the errors it leaves, and which of the asks were met."""

    times: np.ndarray
    """The kept points' times, sorted, in the input's dtype."""
    values: np.ndarray
    """Their values: the samples, or with refit=True the refit ones (the first, last, minimum and
    maximum points and the points around gaps keep their samples)."""
    noise: float
    """The input's white-noise σ, estimated (value units): the rmse pass's noise floor; 0 on irregular
    times (fewer than 90% of the intervals one scan, as in an archive)."""
    rmse: float
    """The time-weighted RMSE of the kept points' lines against the input's, in value units."""
    max_error: float
    """The largest distance, in value, of any input point from the kept points' lines."""
    rmse_met: bool
    """The rmse pass kept every point error_per_point asked for: max_points didn't cut it."""
    max_error_met: bool
    """No input point strays further than max_error from the kept lines (True without max_error)."""
    max_points_met: bool
    """At most max_points were kept: False only when the points around gaps alone exceed it."""

    def __len__(self) -> int:
        return len(self.times)


@dataclass(frozen=True, eq=False)
class Ranking:
    """Every point of a series ordered by significance, and the error of keeping each count.

    Indices are into the input. The inside of a run of non-finite values (all but its first point) is
    never kept, since a kept non-finite value holds until the next kept point: `n` counts the points
    that can be. Keeping k points keeps the `required` ones (first, last, minimum, maximum, the
    first point of each gap with the finite points just before and after it, and with
    include_regular_intervals the first, minimum and maximum of each interval) and the
    k - len(required) last removed; a smaller set is always a subset of a larger one.

    Errors here are time-weighted RMSE of the kept points' lines against the input's, relative to the
    range of the finite values (max - min), as the error_per_point rule reads them:
    `relative_rmse(k)`, `relative_error(keep)`. prune() reports them in value units.
    """

    n: int
    gaps: int
    """How many of the required points are there for gaps (beyond first, last, minimum and maximum)."""
    intervals: int
    """How many are there for include_regular_intervals (beyond the block's first, last, minimum and
    maximum; a point that is both counts here, not in gaps)."""
    _required: np.ndarray = field(repr=False)  # indices into the keepable points, as are the next two
    _removed: np.ndarray = field(repr=False)
    _sq_error: np.ndarray = field(repr=False)  # [r]: relative mean squared error after r removals
    _tau: np.ndarray = field(repr=False)  # empty when no removal costs anything
    _y: np.ndarray = field(repr=False)  # relative to the range; non-finite values as they are
    _live: np.ndarray = field(repr=False)  # the keepable points' indices into the input
    _span: float = field(repr=False)
    _noise: float = field(default=0.0, repr=False)  # the white-noise σ, relative to the range
    _size: int = field(default=0, repr=False)  # the input's length, for the default error_per_point

    @property
    def noise(self) -> float:
        """The input's white-noise σ, estimated in value units by signewton.codec's shared Rust noise
        estimator (12th-order differences with whiteness gating on regular cadences; 2nd divided
        differences with a 90% single-scan cadence gate on irregular times; 0 for short series
        under 128 points or irregular archives without a cadence; see _noise.py)."""
        return self._noise * self._span

    @property
    def min_points(self) -> int:
        return len(self._required)

    @property
    def required(self) -> np.ndarray:
        """Indices always kept, sorted."""
        return np.asarray(self._live[self._required])

    @property
    def removed(self) -> np.ndarray:
        """The other keepable indices in removal order: least significant first."""
        return np.asarray(self._live[self._removed])

    @overload
    def relative_rmse(self, k: None = None) -> np.ndarray: ...

    @overload
    def relative_rmse(self, k: int) -> float: ...

    def relative_rmse(self, k: int | None = None) -> float | np.ndarray:
        """Relative RMSE of keeping k points (min_points <= k <= n), or of every count as an array
        indexed by k (nan below min_points)."""
        if k is not None:
            return float(np.sqrt(max(float(self._sq_error[self.n - self._clip(k)]), 0.0)))
        e = np.sqrt(np.maximum(self._sq_error, 0.0))
        out = np.full(self.n + 1, np.nan)
        out[self.min_points :] = e[::-1]
        return out

    def top(self, k: int) -> np.ndarray:
        """Sorted indices of the k most significant points (k is clipped to [min_points, n])."""
        return np.asarray(self._live[self._top(k)])

    def count(self, error_per_point: float | None = None, noise_floor: bool = True) -> int:
        """The first count k where the relative RMSE falls below error_per_point times the points added
        beyond the required ones: where the error left and the points spent, at that exchange rate,
        meet. More points for a complex block, fewer for a simple one, sublinearly; a fixed rate hardly
        depends on the sampling rate (report/prune.html, "amortized"). At 0 points are free: every point
        (n); at inf none is worth its price: the required points alone (min_points). None:
        default_error_per_point of the input's length.

        noise_floor: read the RMSE as √(e² - σ²), σ the estimated white noise (`noise`): an estimate of
        the error against the signal under the noise, so points that only trace the noise aren't
        bought. Lines through noisy samples leave about σ against them however many are kept, until
        nearly all are."""
        if error_per_point is None:
            error_per_point = default_error_per_point(self._size)
        if not error_per_point >= 0:
            raise ValueError("error_per_point must be non-negative (0 to inf)")
        e = self.relative_rmse()[self.min_points :]
        if noise_floor and self._noise > 0:
            e = np.sqrt(np.maximum(e * e - self._noise * self._noise, 0.0))
        ok = np.flatnonzero(e < error_per_point * np.arange(1, len(e) + 1))
        return self.min_points + int(ok[0]) if len(ok) else self.n

    def refine(self, keep: npt.ArrayLike, passes: int = 2) -> np.ndarray:
        """keep (sorted indices of at least the required points) with each other point moved to where
        it fits best between its neighbours, `passes` times over: about 10-30% lower error, no longer
        nested. O(n) per pass."""
        return np.asarray(self._live[self._refine(self._local(keep), passes)])

    def relative_error(self, keep: npt.ArrayLike) -> float:
        """Relative time-weighted RMSE of any sorted subset that includes the required points."""
        return self.errors(keep)[0]

    def errors(self, keep: npt.ArrayLike, values: np.ndarray | None = None) -> tuple[float, float]:
        """(time-weighted RMSE, largest deviation of any point) of the kept points' lines, at `values`
        (from refit()) or their samples, relative to the range."""
        local = self._local(keep)
        if not len(self._tau):
            return 0.0, 0.0
        sq, worst = errors_kernel(self._tau, self._y, local, self._y[local] if values is None else values)
        return float(np.sqrt(sq)), float(worst)

    def select(
        self,
        error_per_point: float | None = None,
        max_points: int | None = None,
        max_error: float | None = None,
        noise_floor: bool = True,
    ) -> tuple[np.ndarray, bool]:
        """(the sorted indices prune() keeps, whether the rmse pass kept all it asked for)."""
        keep, rmse_met = self._select(error_per_point, max_points, max_error, noise_floor)
        return np.asarray(self._live[keep]), rmse_met

    def refit(self, keep: npt.ArrayLike) -> np.ndarray:
        """Values (relative to the range, from the minimum) at the kept points whose lines fit the
        input best in time-weighted L2, the required points keeping their samples. O(n)."""
        local = self._local(keep)
        if not len(self._tau):
            return np.asarray(self._y[local])
        fixed = np.zeros(self.n, np.bool_)
        fixed[self._required] = True
        return refit_kernel(self._tau, self._y, local, fixed)

    # the same in indices into the keepable points

    def _local(self, keep: npt.ArrayLike) -> np.ndarray:
        return np.asarray(np.searchsorted(self._live, np.asarray(keep, np.int64)))

    def _clip(self, k: int) -> int:
        return int(min(max(int(k), self.min_points), self.n))

    def _top(self, k: int) -> np.ndarray:
        mask = np.ones(self.n, bool)
        mask[self._removed[: self.n - self._clip(k)]] = False
        return np.flatnonzero(mask)

    def _refine(self, keep: npt.ArrayLike, passes: int = 2) -> np.ndarray:
        out = np.array(keep, dtype=np.int64)
        if len(self._tau):
            fixed = np.zeros(self.n, np.bool_)
            fixed[self._required] = True
            refine_kernel(self._tau, self._y, out, fixed, passes)
        return out

    def _select(
        self,
        error_per_point: float | None,
        max_points: int | None,
        max_error: float | None,
        noise_floor: bool = True,
    ) -> tuple[np.ndarray, bool]:
        cap = self.n if max_points is None else int(max_points)
        wanted = self.count(error_per_point, noise_floor)
        if self.min_points > cap:  # the gaps alone exceed it: they win, and nothing is added
            return self._required, wanted == self.min_points
        k = min(wanted, cap)
        if max_error is None or not len(self._tau):
            return self._refine(self._top(k)), k == wanted
        tol = max_error / self._span

        def build(k: int) -> np.ndarray:
            return max_error_kernel(self._tau, self._y, self._refine(self._top(k)), tol)

        # 1. can max_error be met within the cap at all, from the required points alone?
        keep = build(self.min_points)
        if len(keep) > cap:
            return self._relax(tol, cap), wanted == self.min_points
        # 2. it can: the rmse pass takes the rest, its least significant points giving way first
        full = build(k)
        if len(full) <= cap:
            return full, k == wanted
        lo, hi = self.min_points, k
        while hi - lo > 1:
            mid = (lo + hi) // 2
            mid_keep = build(mid)
            if len(mid_keep) <= cap:
                lo, keep = mid, mid_keep
            else:
                hi = mid
        return keep, False

    def _relax(self, tol: float, cap: int) -> np.ndarray:
        """The max_error pass from the required points at about the smallest tolerance above tol that
        fits in cap points (a bisection to 0.1%; its count isn't quite monotone in the tolerance): about
        the tightest bound on every point's error the cap allows."""
        base = self._required
        hi = errors_kernel(self._tau, self._y, base, self._y[base])[1]  # the pass adds nothing at this bound
        best = base
        lo = tol if tol > 0 else hi * 1e-12
        while hi > lo * 1.001:
            mid = float(np.sqrt(lo * hi))
            keep = max_error_kernel(self._tau, self._y, base, mid)
            if len(keep) <= cap:
                hi, best = mid, keep
            else:
                lo = mid
        return best


def _offsets(times: npt.ArrayLike, n: int) -> np.ndarray:
    """Times as float64 offsets from the first, validated."""
    t = np.asarray(times)
    if t.shape != (n,):
        raise ValueError("times and values must be 1-D arrays of the same length")
    if np.issubdtype(t.dtype, np.datetime64) or np.issubdtype(t.dtype, np.timedelta64):
        t = t.view(np.int64)
    if n and np.issubdtype(t.dtype, np.integer):
        dt = np.diff(t)
        if np.any(dt < 0):
            raise ValueError("times must be non-decreasing")
        return np.concatenate(([0.0], np.cumsum(dt, dtype=np.float64)))  # exact steps, no int64 overflow
    tau = np.asarray(t, dtype=np.float64)
    if n and (not np.all(np.isfinite(tau)) or np.any(np.diff(tau) < 0)):
        raise ValueError("times must be finite and non-decreasing")
    return np.asarray(tau - tau[0]) if n else tau


def _interval_ids(t: np.ndarray, interval: IntervalLike) -> np.ndarray:
    """Which regular interval each time falls in: floor(t / interval), counted from 0 (the Unix epoch
    for datetime64). interval: a timedelta64 (or datetime.timedelta) for datetime64 or timedelta64
    times, a number in the times' units otherwise."""
    if t.dtype.kind in "mM":
        if not isinstance(interval, (np.timedelta64, datetime.timedelta)):
            raise TypeError("include_regular_intervals must be a timedelta64 for datetime64 or timedelta64 times")
        step = np.timedelta64(interval)
        if np.datetime_data(step.dtype)[0] in ("Y", "M"):
            raise ValueError("include_regular_intervals can't be in months or years: they aren't one length")
        if not step > np.timedelta64(0, "s"):
            raise ValueError("include_regular_intervals must be positive")
        if t.dtype.kind == "M":
            t = t - np.datetime64("1970-01-01").astype(t.dtype)
        return np.asarray(t // step)
    if isinstance(interval, (np.timedelta64, datetime.timedelta)):
        raise TypeError("include_regular_intervals must be a number, in the times' units, for numeric times")
    if not (np.isfinite(interval) and interval > 0):
        raise ValueError("include_regular_intervals must be finite and positive")
    if t.dtype.kind in "iu" and float(interval).is_integer():
        interval = int(interval)  # exact: float64 can't tell nanoseconds apart at epoch scale (3.6e12 for an hour)
    return np.asarray(np.floor_divide(t, interval))


def _first(groups: np.ndarray) -> np.ndarray:
    """Positions where a run of equal values in groups starts."""
    if not len(groups):
        return np.empty(0, np.int64)
    return np.flatnonzero(np.concatenate(([True], groups[1:] != groups[:-1])))


def _interval_points(t: np.ndarray, x: np.ndarray, live: np.ndarray, interval: IntervalLike) -> np.ndarray:
    """Indices into the input of each regular interval's first keepable point and first minimum and
    maximum of its finite values. O(n)."""
    ids = _interval_ids(t, interval)
    out = [live[_first(ids[live])]]
    f = live[np.isfinite(x[live])]
    if len(f):
        g, xf = ids[f], x[f]
        start = _first(g)
        counts = np.diff(np.append(start, len(f)))
        for reduce in (np.minimum, np.maximum):
            hit = np.flatnonzero(xf == np.repeat(reduce.reduceat(xf, start), counts))
            out.append(f[hit[_first(g[hit])]])
    return np.concatenate(out)


def rank(times: npt.ArrayLike, values: npt.ArrayLike, include_regular_intervals: IntervalLike | None = None) -> Ranking:
    """Rank the points (times[i], values[i]) of a series read as straight lines between them.

    times: non-decreasing, datetime64 or numbers (repeated times are allowed: a vertical step).
    values: floats, same length. A run of non-finite values is a gap: its first point and the finite
    points around it are kept, and a kept non-finite value holds until the next kept point.
    include_regular_intervals: also require the first, minimum and maximum of each interval of this
    length (prune()).
    """
    x = np.asarray(values, dtype=np.float64)
    if x.ndim != 1:
        raise ValueError("times and values must be 1-D arrays of the same length")
    n = len(x)
    tau = _offsets(times, n)

    finite = np.isfinite(x)
    base = np.zeros(n, bool)  # first, last, minimum, maximum (and each regular interval's below)
    if n:
        base[[0, n - 1]] = True
    lo = hi = 0.0
    every = bool(finite.all())
    if every:  # no gaps, the usual case: none of their masks
        live = np.arange(n)
        if n:
            low, high = int(np.argmin(x)), int(np.argmax(x))
            base[low] = base[high] = True
            lo, hi = float(x[low]), float(x[high])
    else:
        kind = np.where(finite, 0, np.where(np.isnan(x), 1, np.where(x > 0, 2, 3)))
        start = ~finite
        start[1:] &= kind[1:] != kind[:-1]  # each gap's first point, and where it changes between nan and ±inf
        near = np.zeros(n, bool)  # the finite points just before and after a gap
        near[:-1] |= finite[:-1] & ~finite[1:]
        near[1:] |= finite[1:] & ~finite[:-1]
        if finite.any():
            fi = np.flatnonzero(finite)
            base[fi[np.argmin(x[fi])]] = base[fi[np.argmax(x[fi])]] = True
            lo, hi = float(x[fi].min()), float(x[fi].max())
        live = np.flatnonzero(finite | start)  # the inside of a gap is never kept

    intervals = 0
    if include_regular_intervals is not None:
        block = base.copy()
        base[_interval_points(np.asarray(times), x, live, include_regular_intervals)] = True
        intervals = int(np.count_nonzero(base & ~block))
    if every:
        req = base
        gaps = 0
    else:
        required = base | start | near
        req = required[live]
        gaps = int(np.count_nonzero(required & ~base))

    m = len(live)
    duration = tau[live[-1]] - tau[live[0]] if m else 0.0
    if m < 3 or duration <= 0 or hi <= lo:
        # nothing to weigh by (all at one time) or nothing to lose (constant): any removal is free
        rest = np.flatnonzero(~req)
        return Ranking(
            m,
            gaps,
            intervals,
            np.flatnonzero(req),
            rest,
            np.zeros(len(rest) + 1),
            np.empty(0),
            np.zeros(m),
            live,
            0.0,
            _size=n,
        )
    y = (x[live] - lo) / (hi - lo)
    t = (tau[live] - tau[live[0]]) / duration
    order, delta = rank_kernel(t, y if every else np.where(np.isfinite(y), y, 0.0), ~req)
    return Ranking(
        m,
        gaps,
        intervals,
        np.flatnonzero(req),
        order,
        np.concatenate(([0.0], np.cumsum(delta))),
        t,
        y,
        live,
        float(hi - lo),
        noise(tau, (x - lo) / (hi - lo)),
        n,
    )


def prune(
    times: npt.ArrayLike,
    values: npt.ArrayLike,
    error_per_point: float | None = None,
    max_points: int | None = None,
    max_error: float | None = None,
    refit: bool = False,
    noise_floor: bool = True,
    include_regular_intervals: IntervalLike | None = None,
) -> Pruned:
    """The points to keep of a series read as straight lines between them: a Pruned with their times and
    values, the RMS and largest error they leave, and which of the asks were met.

    Two passes choose them. The rmse pass ranks every point by how much it lowers the time-weighted RMSE
    and keeps as many as error_per_point asks for, above the noise floor; the max_error pass then adds points wherever a kept
    line strays further than max_error from the input.

    error_per_point: the rmse pass keeps the first count where the time-weighted RMSE left, relative to
        the block's range (max - min), falls below this many times the points added: an exchange rate,
        best chosen as (the RMSE you'd accept) / (at how many points), e.g. 0.002 / 360 for 0.2% at
        360 points. A rate, not a count: a simple block stops sooner, a complex one goes on (cap it
        with max_points). 0 keeps every point (with max_points: the best max_points); inf none beyond
        the required ones (with max_error: the max_error pass alone). None (the default):
        ERROR_AT_A_TENTH / (len(values) / 10), 0.1% of the range at a tenth of the points; scaled by
        the length, it keeps about the same density in long blocks as in short ones, but fewer points
        per hour at a slower sampling rate.
    noise_floor: the rmse pass reads its RMSE above the input's white noise, √(rmse² - σ²) with σ
        estimated by signewton.codec's shared noise-floor estimator (`noise` of the result), so it
        doesn't keep points that only trace the noise: a quiet block of noise keeps about a tenth as
        many. Smooth and quantized signals hardly change (σ is about 0). Only on raw scans: σ is 0
        (no floor) unless at least 90% of the intervals are one scan, so a swinging-door or deadband
        archive, whose points look like noise but aren't, is left alone; pass False for an archive
        on a regular grid (an interpolated or resampled one) or other already-compressed input. Narrow spikes on the noise
        are cheap in a time-weighted RMSE either way: max_error (a few σ) keeps them.
    max_points: a hard cap on the points kept (at least 4: the first, last, minimum and maximum).
    max_error: no input point strays further than this, in value units, from the kept lines: each line
        that strays further is split by farthest reach (from each kept point, the line to the farthest
        point it can reach within max_error; 4% more points than the fewest on slow process data). If
        that exceeds max_points, the rmse pass gives way, least significant points first, while
        max_error still holds; if max_error can't be met within max_points even without the rmse pass,
        it is relaxed to the smallest bound the cap allows (`max_error` of the result is the bound
        reached). A max_error below the noise's σ keeps about half the points or more, and warns.
        signewton/prune/README.md, "How the guards work", has the details and their costs.
    refit: experimental: instead of the samples, values at the kept times that fit the input best in
        time-weighted L2 (lower RMSE, mostly on smooth or step-like signals); the first, last, minimum
        and maximum points and the points around gaps keep their samples. max_error isn't checked
        again: `max_error_met` says whether it still holds. Not with include_regular_intervals.
    include_regular_intervals: also keep the first point and the minimum and maximum of each interval
        of this length (a timedelta64 for datetime64 times, a number in the times' units otherwise),
        aligned to multiples of it from 0 (the Unix epoch for datetime64): np.timedelta64(1, "h")
        keeps each clock hour's first, minimum and maximum (UTC), so they can be read back exactly
        from the kept points. Like the block's own required points, they cost nothing in the rmse
        pass's exchange rate, and they are kept past max_points if need be (with a warning). Not with
        refit: it keeps these points' samples but its other values can stray past them (as they can
        past the block's own range), so the minimum and maximum wouldn't read back exactly.

    The first, last, minimum and maximum points are always kept. A run of non-finite values (a gap)
    keeps its first point and the finite points just before and after it, past max_points if need be
    (with a warning, and `max_points_met` False); a kept non-finite value holds until the next kept
    point.
    """
    if refit and include_regular_intervals is not None:
        raise ValueError(
            "refit can't be combined with include_regular_intervals: refit values could stray "
            "past an interval's minimum or maximum, which then wouldn't read back exactly"
        )
    t = np.asarray(times)
    x = np.asarray(values, dtype=np.float64)
    r = rank(t, x, include_regular_intervals)
    if max_points is not None and max_points < min(4, len(x)):
        raise ValueError("max_points must be at least 4 (the first, last, minimum and maximum points)")
    if max_error is not None and not (np.isfinite(max_error) and max_error >= 0):
        raise ValueError("max_error must be finite and non-negative")
    keep, rmse_met = r._select(error_per_point, max_points, max_error, noise_floor)
    idx = r._live[keep]
    out = x[idx].copy()
    rmse = worst = 0.0
    if len(r._tau):
        c = r._y[keep]
        if refit:
            fixed = np.zeros(r.n, np.bool_)
            fixed[r._required] = True
            c = refit_kernel(r._tau, r._y, keep, fixed)
            free = ~fixed[keep]
            out[free] = np.min(x[np.isfinite(x)]) + c[free] * r._span
        sq, worst = errors_kernel(r._tau, r._y, keep, c)
        rmse, worst = np.sqrt(sq) * r._span, worst * r._span
    max_error_met = max_error is None or worst <= max_error * (1 + 1e-12)
    max_points_met = max_points is None or len(idx) <= max_points
    if not max_points_met:
        why = [f"{r.gaps} for gaps (non-finite values)"] if r.gaps else []
        why += [f"{r.intervals} for include_regular_intervals"] if r.intervals else []
        warnings.warn(
            f"prune: {len(idx)} points kept, over max_points={max_points}: the required points alone "
            f"are {r.min_points} ({', '.join(why)})",
            stacklevel=2,
        )
    if max_error is not None and r._span > 0 and r.n >= NOISE_MIN_POINTS:
        sigma = r.noise
        if max_error < sigma:
            warnings.warn(
                f"prune: max_error={max_error:g} is below the noise (σ ≈ {sigma:.3g}): the max_error "
                "pass keeps about half the points or more",
                stacklevel=2,
            )
    return Pruned(t[idx], out, r.noise, float(rmse), float(worst), rmse_met, max_error_met, max_points_met)
