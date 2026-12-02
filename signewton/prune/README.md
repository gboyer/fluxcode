# signewton.prune

A prepass for storage and processing: keep the points of a time series that carry its shape, read
as straight lines between them. Unlike signewton.codec, which keeps every sample within a bound, signewton.prune
keeps a subset of the points, far fewer and much lossier.

```python
import signewton.prune

p = signewton.prune.prune(t, x, error_per_point=0.002 / 360)  # 0.2% of the range at 360 points
p = signewton.prune.prune(t, x)  # default: 0.1% at a tenth of the points
p.times, p.values  # the kept points
p.rmse, p.max_error  # the errors they leave, in value units
p.noise  # the white-noise σ the rmse pass reads above
p = signewton.prune.prune(t, x, max_points=360, max_error=0.5)  # with guards
p.rmse_met, p.max_error_met, p.max_points_met  # which asks were met
p = signewton.prune.prune(t, x, error_per_point=0.002 / 360, max_points=720)  # ... and at most 720
p = signewton.prune.prune(t, x, error_per_point=0, max_points=36)  # the best 36 points
p = signewton.prune.prune(t, x, error_per_point=np.inf, max_error=0.5)  # the max_error pass alone
p = signewton.prune.prune(t, x, include_regular_intervals=np.timedelta64(1, "h"))  # each hour's first, min, max
```

Two passes choose the points:

- **The rmse pass** (`error_per_point`): one O(n log n) pass orders every point by significance,
  bottom-up: it removes the point whose removal adds the least time-weighted error, integrated
  exactly per segment, and records the error of every count. The count is the first where the RMSE
  left, relative to the block's range, falls below `error_per_point` times the points added: error
  and points traded at a fixed rate, more points for complex blocks, fewer for simple ones,
  sublinearly. Two O(n) refinement passes then move each point to where it fits best between its
  neighbours (4-6% above the optimal choice on 1 h blocks).
- **Choosing `error_per_point`.** Think of it as "Y RMSE at X points": `error_per_point = Y / X`
  (0.002 / 360 for 0.2% of the range at 360 points). Only the ratio counts (0.4% at 720 is the
  same setting), and X is not a target: a simple block stops well before it, a complex one goes
  past, so add `max_points` if X is a ceiling. A fixed rate keeps about as many points of an hour
  at any sampling rate; for blocks H times as long, divide it by H (that keeps about as many per
  hour on signals with structure). **The default** (`None`) is 0.1% at a tenth of the input's
  points, `ERROR_AT_A_TENTH / (len(values) / 10)` (2.8e-6 for an hour of 1 s scans, no cap): on
  the report's corpus 158 points per hour on average (median 78, the most 614, 21% of blocks over
  360). Since it scales with the input's length, it does the H for you, but it keeps 0.1-0.6x as
  many points per hour at 10 s scans as at 1 s: it is partly a compression ratio. Choose a rate
  for your data rather than rely on it.
  `error_per_point=0` makes every point worth keeping (with `max_points`: the best `max_points`);
  `np.inf` keeps only the required points (with `max_error`: the max_error pass alone).
  By default the RMSE is read above the input's own white noise (`noise_floor`, below), so the pass
  doesn't buy points that only trace the noise.
- **The max_error pass** (`max_error`): no input point strays further than this, in value units,
  from the kept lines. It only adds points (see below). At the same guarantee it keeps far fewer
  points than swinging door, and it also covers what a range-relative error can't (a quiet block's
  own dither, a glitch that sets a block's range, the block length). A `max_error` below the noise
  keeps most of the points, as swinging door does (at σ about half, at 0.6σ two thirds); `prune`
  warns then, with σ the noise floor's estimate. A `max_error` of a few σ is also what keeps narrow
  events on the noise (spikes of a few seconds in an hour), which a time-weighted RMSE counts as
  cheap.

And a cap:

- **`max_points`**: a hard cap, at least 4. `max_error` takes precedence over the rmse pass: over
  the cap, the rmse pass's points give way (least significant first) while `max_error` still holds
  (`rmse_met` is then false); if `max_error` can't be met within the cap even without them, it is
  relaxed to the smallest bound that fits (`max_error_met` false, and `max_error` of the result is
  the bound reached).

**Required points.** The first and last points (to stitch blocks back together), the minimum and
the maximum are always kept. A run of non-finite values (a gap) keeps its first point and the
finite points just before and after it; a kept non-finite value holds until the next kept point,
so the inside of a gap needs none. These gap points are kept even past `max_points`: then
`max_points_met` is false and `prune` warns.

**`include_regular_intervals`** applies the same rule to each interval of a given length: its first
point, minimum and maximum are required too, so they can be read back exactly from the kept points
(an hour's open, low and high in a week-long block, with no side table). The interval is a
`timedelta64` for `datetime64` times (`np.timedelta64(1, "h")`), a number in the times' units
otherwise, and intervals are aligned to its multiples from 0: the Unix epoch, so clock hours and days
in UTC. An interval's first point is its first keepable one (an interval that opens inside a gap: the
next gap start or finite point); its minimum and maximum are over finite values. Not forced: each
interval's last point (it sits next to the next interval's first, so it adds little) and its mean
(no choice of points makes it exact; its error is at most the interval's RMSE). Like the gap points,
they are kept past `max_points`, with a warning, and the rmse pass's rate doesn't count them as
points added. On the report's corpus (day blocks at a week-summary store's rate, θ = 0.001 / 131,072
per week, hourly; report/prune.html, "Regular intervals") that forces 2-3 points per hour, and on most
signals the rmse pass buys about as many points as without, a few fewer. The exception is a quiet
block at its noise floor: its lines already leave about σ, so the pass stops at the required points;
an hour's minimum and maximum are noise extremes, lines pinned to them leave a little more than σ,
and the pass then buys points all over the block until the error is back at the floor (the quiet
tank level: 1 → 123 points per hour; white noise 0 → 8; motor current 2 → 10). `max_points` bounds
it. Finding them is one O(n) pass: on a day of 1 s scans, prune takes +0.4-0.5 ms (+2-3%). Not with `refit`: it keeps these points' samples, but
its other values can stray past them, as they already can past the block's own range, and then an
interval's minimum and maximum would no longer read back exactly. That is stricter than `refit` is
about the block, on purpose: exact read-back is what the intervals are for.

**The noise floor** (`noise_floor=True`, the default). Lines through noisy samples leave about the
noise's σ against them however many points are kept, until nearly all are, so the rmse pass on a
quiet, noisy block keeps buying points that trace the noise: the range is a few σ, and the noise
looks like signal relative to it. With the floor it stops on √(e² - σ²) instead of e, an estimate of
the error against the signal under the noise. σ is computed by `signewton.codec`'s shared Rust noise
estimator (`signewton_rs.estimate_noise`, wrapped in `signewton/prune/_noise.py`; `p.noise` reports it):
regular-cadence series use 12th-order differences with whiteness gating, lower-subband anti-alias
fallback, and a first-difference step cap, while irregular-cadence series use normalized second
divided differences with lag-1 whiteness gating. Smooth and quantized signals read 0 and don't
change. Nothing is smoothed: the kept points are still samples, and the ranking is the same; only
where it stops moves.

Like every noise estimate (a variogram's nugget, the Allan variance, a spectrum's floor), it assumes
the times were chosen independently of the values. An archive's weren't: swinging door or a deadband
keeps a point because of its value, and on a smooth tag its points pass tests of white noise as well
as raw scans do (temperature: σ read as 3x the scans' noise, about the CompDev, and the floor then
doubled the error). That can't be told from the values, only from the times, so irregular timestamps
only run the noise floor when they have a regular cadence: at least 90% of intervals within one
scan, using the exact same cadence check as `signewton.codec`. Short series (< 128 regular samples, or
fewer than 254 single-scan triplets on irregular times) return `0`. Dense scattered non-finite
samples (roughly >= 20% random NaNs, or every 4th sample NaN, leaving too few unmasked windows)
also return `0`, whereas contiguous gaps and <= 10% random NaNs preserve the estimate. On
irregular/gapped timestamps, plain white noise keeps the floor, while strongly curved or spiky
signals may conservatively return `0` under the 2nd-difference lag-1 whiteness gate. An archive,
or times jittered by more than half a scan, get none (`noise` 0). For an archive on a regular grid
(resampled), pass `noise_floor=False`.

On the report's corpus (1 h blocks, 1 s scans), at `error_per_point=0.0015` the noise-dominated
signals keep a fraction of the points (white noise 95 → 12 per hour, motor current 67 → 12, the quiet tank level 77 → 11, vibration
47 → 15) and smooth or quantized ones the same (temperature, tank level, valve, totalizer, sine), for
0-10% more RMSE against the scans. On pure noise (120 hours), the kept lines are closer to the signal
under it on average (0.28σ against 0.33σ RMSE; the worst hour 0.50σ against 0.38σ, where the lines
from the required minimum and maximum lean on the few points left). Calibrated to the same total
(36 per hour), it reaches the least mean RMSE possible for it, with roughly half the median error of
the rule without the floor. Its cost is the sampling rate: correlated noise (a time constant of a few
scans) reads partly as signal at 1 s and as noise at 10 s, so such a signal keeps fewer points per
hour at 10 s. With the floor, a lower `error_per_point` no longer buys noise, which is what makes
the default's low rate usable: without the floor, at the default, white noise keeps 2,941 of 3,600
points per hour and motor current 2,705; with it 23 and 21. Noise-dominated signals level off at
what their content needs, and only signals with structure at finer scales keep more. Narrow spikes
on the noise (a pyrometer's hot items, about 10 s wide) are cheap in a time-weighted RMSE with or
without the floor: a lower `error_per_point` (the default) or a `max_error` of a few σ keeps them. Scoring against a smoothed copy instead (Savitzky-Golay, a running
median) was measured and not adopted: it keeps as many points on noise (a line through noisy samples
is no closer to a smooth curve), needs a window, and shaves narrow peaks.

**`refit=True`** (experimental): the same times, with the values whose lines fit the input best in
time-weighted L2 instead of the samples (a tridiagonal solve, O(n)); the required points keep their
samples. On the report's corpus it lowers the RMSE by about a tenth, almost all of it on smooth or
step-like signals (0.5-0.7x), 1-4% on noisy ones. The values are no longer readings, and
`max_error` isn't checked again: `max_error_met` says whether it still holds.

## How the guards work

`prune` with `max_error` and `max_points` spends its budget in a fixed order:

1. **The required points.** They alone exceed `max_points` only through gaps (above).
2. **`max_error`, if it can be met within the cap.** The max_error pass, run from the required
   points alone, says whether it can.
3. **The rmse pass takes what is left.** The k most significant points of the ranking (k from
   `error_per_point`), refined, then the max_error pass. If that exceeds the cap, k is lowered by
   bisection to the largest that fits; since the ranking is nested, the least significant points
   give way first, and the max_error pass is rerun each time.
4. **If `max_error` can't be met within the cap** even without the rmse pass, it is relaxed: a
   geometric bisection between `max_error` (doesn't fit) and the error of the required points alone
   (fits without adding any) finds about the smallest bound whose max_error pass fits, to 0.1%.

The max_error pass is always the last step: adding a point can make the error worse (a vertex on a
noise spike tilts both lines next to it), so the guarantee must be established on the final set.

**The max_error pass (farthest reach).** Each line between kept points that strays more than
`max_error` from the input is split from its left end: from the anchor, scan on while some line
from it could still pass within `max_error` of every point scanned so far (each point bounds the
slope from below and above; the bounds must overlap), note the last point whose own chord satisfies
them, and when the bounds cross, make that point the next anchor. Swinging door uses the same slope
bounds but ends the line at the first point the chord can't reach; with noise, a later point often
can be reached again. On the report's 18 slow signals (1 h blocks) this keeps 1-5x fewer points
than the swinging-door rule (vibration 36 against 176 per hour, batch 23 against 73, temperature
509 against 766) at the same cost, and 4% more than the fewest points that meet `max_error` (up to
20% more on the noisiest signals; exact by dynamic programming over all feasible lines, about 38x
slower).

**Cost.** Each step is linear: picking the k most significant points is a mask over the removal
order (one pass); a refine pass scans each point between its kept neighbours twice; the max_error
pass scans each line once for its worst point and once more where it strays (points between a jump
target and where the bounds crossed are scanned again, so a pathological signal can cost more).
Without a binding cap, `max_error` adds about 2 passes; giving way adds a bisection of about
log2(k) attempts of 6-7 passes; relaxing adds about 12-15 max_error passes of 2 passes each.
`bench/PRUNE_RESULTS.md` has the measured cost: +3-63% over the ranking (+14-31% for the rmse pass alone at 3,600
points, +1-22% at 86,400 and more).

Measured and not adopted (report/prune.html): the max_error pass first and ranking again with its
points fixed (same RMSE at the same count, 3-5x slower); a secant search for the relaxed bound
(fewer max_error passes on average, twice as many at worst); trying every k instead of bisecting
(0.4% lower RMSE on average); splitting the worst segment at its worst point when the cap binds
(1.3-1.7x larger errors).

## Experiments

`signewton.prune._api.rank(t, x)` gives the steps (not part of the API): `r.relative_rmse()` (the error of
every count, relative to the block's range, before the noise floor), `r.noise`, `r.top(k)` (nested),
`r.refine(...)`, `r.select(...)`, `r.refit(...)`, `r.errors(...)`.

The experiments behind the choices are in
[experimental/make_prune_report.py](../../experimental/make_prune_report.py) (`report/prune.html`):
ranking quality against the optimum, top-down splitting, Visvalingam-Whyatt, swinging door, LTTB
and others; nine stopping rules on 12 slow signals in 1 h blocks, with their stability under
sampling rate and block length; what the error should be relative to (six more signals); the noise
floor (with a pyrometer: narrow spikes and quiet hours); the guards
against swinging door and the max_error pass against its alternatives; refit; swinging-door archives
as input; speed. [bench/prune.py](../../bench/prune.py) times every call
([bench/PRUNE_RESULTS.md](../../bench/PRUNE_RESULTS.md)): about 0.45 ms for an hour of 1 s scans and
17 ms for a day, on an M3 (one core).
