# signewton.codec — reference encoder

How the `signewton.codec` package encodes. The format it writes is specified in [SPEC.md](SPEC.md).

- **Scope:** its parameters, how it divides a series into blocks, the algorithm for one block, and
  the guarantees that follow.
- **Not format rules:** any writer of valid block groups conforms. This encoder's choices (the step,
  the anchor, the order, the time reference) are its own.
- **API:**
  - encoding: `encode_group`, `encode_blocks`, `encode_tagged`, bulk `encode`;
  - decoding: `decode_group`, bulk `decode`;
  - updating: `update`, `upsert`;
  - lossless container ops & time helpers: `split_tagged`, `concat`, `time_block_sizes`, `contiguous_ranges`;
  - parameters & inputs: `Params`, `SeriesInput`, `TimeBlockSizing`.
- **Related:**
  - speed and implementation notes: [PERFORMANCE.md](PERFORMANCE.md);
  - measured noise-floor behaviour, and what to check on your data: [TUNING.md](TUNING.md);
  - the experiments behind the design: [REPORT.md §11](../experimental/REPORT.md#11-power-of-two-quantization-the-signewton.codec-design).

## 1. Parameters

- **All parameters are encoder-only.** The block group is self-describing (SPEC.md §1): a decoder
  needs only the block group.
- Timestamps are data, not parameters (§4), and so is the division into blocks (§2).

| parameter | values | default | effect |
|---|---|---|---|
| `max_quantize_bits` | min–16 | 16 | the finest step (hard), `B` in §5.1 |
| `min_quantize_bits` | 1–max | 6 | the coarsest step (hard) |
| `diff_orders` | non-empty subset of {0, 1, 2, 3} | {0, 1, 2, 3} | predictor orders to choose from (§5.6) |
| `grids` | binary, decimal, rational | rational | which grids a block may take, each level adding to the one before: 2^e; 10^p too (§5.3); scaled grids too (§5.4) |
| `noise_floor_sigma` | off (0), or f > 0 | 0.25 | the noise floor (§5.2) |
| `target_bits_per_sample` | off, or ≥ 6 | off | soft per-block-group size cap (§5.8) |
| `time_error` | 0–0.5 | 0 (exact) | how far a timestamp may move, per interval (§4) |

Two additional encoder options live outside `Params` because their scope differs from the scale-free fidelity policy above:
- **`absolute_tolerance`** (default `0`, off; keyword argument on single-series encode/update functions and a field on `SeriesInput`): physical-unit error bound specific to each series.
- **`effort`** (`1–9`, default `4`; keyword argument on all encode/update/container functions): group-level compression effort; never changes decoded values.

- **`max_quantize_bits`:** a block's snapped power-of-two grid spans at most 2^max steps
  (65,535 at 16, §5.1).
- **`min_quantize_bits`:** neither the noise floor nor the target coarsens a block past 2^min
  steps across its range.
- **`noise_floor_sigma`:** on blocks whose residual looks like white measurement noise, coarsen
  the step to at most f·σ for the whole block.
  - 0.1–0.5 recommended.
  - Turn it off per tag where high-frequency content matters (vibration, harmonics).
  - With irregular times it applies only to blocks with a cadence (§5.2): a jittered clock or
    one with gaps gets it, a sparse swinging-door archive or events get none.
- **`target_bits_per_sample`:** a guard against unexpectedly high usage, not a way to squeeze
  signals whose shape you don't know.
- **`absolute_tolerance`:** a per-tag setting for a signal whose useful accuracy is known (a
  transmitter's ±0.1% of span, a thermocouple's ±0.5 °C), not a set-and-forget default: it is in
  the tag's units, so it needs what is known of the tag's range over its life. It permits error,
  it doesn't bound it: each block's step may coarsen up to 2·`absolute_tolerance`, even past
  `min_quantize_bits` (so a quiet block spanning 0.1 °C with `absolute_tolerance=0.5` is not
  forced to 64 levels), while the noise floor may still coarsen further where noise dominates.
  Where `absolute_tolerance` sets the step and the block has no coarser exact grid (no index gcd,
  no rational grid, §5.4) and isn't already exact on 2^e (decoded data stays a fixed point), the step is a scaled grid of N points of 2^(e−4), N = ⌊2·`absolute_tolerance`
  / 2^(e−4)⌋ (17–31): 94–100% of the allowance instead of 50–100%. That takes `grids="rational"`
  (the default): `"binary"` and `"decimal"` allow only power-of-two and decimal steps, so there
  the step is 2^e, 50–100% of the allowance. Decimal data whose step is at least 2·`absolute_tolerance`
  stays exact. Measured on the realistic corpus (`experimental/value/tolerance_span.py`, mean of
  46 signals):

  | `absolute_tolerance` | 0 | 0.01% of span | 0.1% of span | 1% of span |
  |---|---|---|---|---|
  | bits/sample | 4.16 | 3.86 (−7%) | 2.92 (−30%) | 2.05 (−51%) |
  | of which the scaled step | | −1% | −3% | −3% |

  Noise-floored signals gain only once `absolute_tolerance` passes their floor (f·σ/2); smooth or
  oversampled ones (line voltage 5.4 → 1.4 b/s at 0.1%, a batch profile 5.2 → 1.8) gain most.
  A coarser step can break an exact grid (a ramp's second differences pick up rounding: up to
  0.003 b/s more).
- **`effort`:** changes the size and the encode time, never the decoded values.
- **`time_error`:** 0 stores timestamps exactly. e > 0 rounds each block's times to a coarse
  1-2-5 step for which 95% of them move by at most e times their own interval (none more than e
  mean intervals), which puts a jittered clock back on its grid (§4 says which step).
  - About 5× the clock's jitter (σ over the interval) makes it regular: 0.05 for 1% jitter.
  - The values see the rounded times: a block that becomes regular gets the noise floor of regular
    times (§5.2).

**Precedence.** With e_fine the §5.1 exponent at `max_quantize_bits` and e_coarse the one at
`min_quantize_bits`:
1. a block starts at e_fine;
2. the noise floor raises it on gated blocks;
3. it is clamped to e_coarse;
4. decimal detection looks for a decimal grid coarser than that step (or an exact power-of-two
   grid coarser still, §5.3);
5. the index gcd scales the grid the block is on, or the rational search finds one (§5.4);
6. the target (if set and the block group is over budget) coarsens blocks further, never past
   e_coarse.

With both the noise floor and the target on, each block takes the coarser step.

**Effort.** Each effort picks:
- the residual layout: 16 bit planes or 2 byte planes (SPEC.md §1, §5; recorded in header bit 0 for
  untagged groups, or per-series in `series_layouts` for tagged groups);
- **zstd block flushing** (enabled at every effort level):
  1. **Series table flush:** in a tagged group, always end a zstd block immediately after the series
     table so tag text gets its own entropy tables.
  2. **Density flushes** (all untagged/single-series groups, and tagged groups at efforts 1–4): when
     a single residual plane is at least `FLUSH_MIN_PLANE_BYTES` (1 KiB), end a zstd block after the
     per-block metadata columns and after each dense residual plane (more than 1/16 of its bytes
     non-zero). Inside each residual plane of a tagged group, also end a zstd block at a series
     boundary whenever both sides are at least `SERIES_FLUSH_MIN_BYTES` (16 KiB).
  3. **Order-0 entropy flushes** (multi-series tagged groups at efforts 5–9, gated by the same
     `FLUSH_MIN_PLANE_BYTES` 1 KiB threshold so small groups stay unflushed): track the running
     byte histogram across consecutive series pieces inside `residual_planes` and end a zstd block
     before a piece whenever giving it its own order-0 table saves strictly more than
     `ENTROPY_FLUSH_PENALTY_BYTES` (64 bytes).
  - Every zstd block has its own literal Huffman table; the frame is an ordinary one either way.
- the zstd levels.

| effort | layout (untagged / 1-series) | layout (multi-series tagged) | frame (multi-series) | zstd |
|---|---|---|---|---|
| 1 | heuristic | per-series heuristic | density flushed | 1 |
| 2 | heuristic | per-series heuristic | density flushed | 3 |
| 3–4 | best (uniform) | best (uniform) | density flushed | 3 |
| 5–8 | best (uniform) | per-series trial (level 1) | entropy flushed (≥ 1 KiB) | 3 |
| 9 | best (uniform) | best of per-series & uniform | entropy / density flushed | 3 and 9 |

- **Heuristic layout:** byte planes if fewer than `BYTE_PLANES_MAX_SHARE` (1%) of zigzagged
  residuals reach 128, else bit planes. One compression. On multi-series tagged groups at efforts
  1–2, this rule runs independently on each series so narrow and wide channels do not interfere.
- **Best layout (uniform):** both layouts across the whole group, the smaller kept. Ties go to byte
  planes (they decode faster). The heuristic's predicted winner runs first so it establishes a tight
  early-abort bound.
- **Per-series trial (`per_series`, efforts 5–8 on multi-series tagged groups):** for each series of
  at least `TRIAL_MIN_PLANE_BYTES` (64 plane bytes = 512 samples) with any non-zero residual, try
  both byte planes and bit planes at zstd level 1 (heuristic winner first with early-abort, ties to
  byte planes). All-zero-residual series take byte planes directly; shorter series fall back to the
  per-series 1% heuristic. Combined with gated order-0 entropy flushing, this substantially reduces
  the mixed-channel size penalty on heterogeneous tagged groups. Because efforts 5–8 do not also
  compress the uniform density-flushed layouts, an individual small or homogeneous tagged group can
  occasionally come out slightly larger at effort 5–8 than at effort 4.
- **Effort 9 (`best_per_series`)** compresses at both zstd levels 3 and 9 and keeps the smaller
  (zstd 9 alone is larger on about a fifth of block groups). On multi-series tagged groups it tries
  both the per-series entropy-flushed layout and both uniform density-flushed layouts (with
  early-abort seeded from the per-series winner), so effort 9 is never larger than efforts 3–8.
- **Tagged multi-series ordering (`encode_tagged`):** each series' blocks are encoded independently
  (so every series decodes bit-for-bit as it would alone). Before packing, series are ordered by
  `order`: `"shape"` (default: O(n) 17-bin histogram of zigzagged residual bit widths, sorted by
  `(p95, mean, tag)`), `"tag"` (bytewise UTF-8), or `"input"` (caller order).
- **Ordering of sizes:**
  - no untagged block group grows from effort 3 to 9;
  - no tagged block group grows from effort 3–4 or 5–8 to effort 9 (efforts 5–8 can occasionally be
    larger than effort 4 on small or homogeneous tagged groups);
  - effort 1 uses zstd level 1 and efforts 1–2 compress one layout only.
- **Efforts sharing settings** leave room for later strategies; their output may change when
  they get one.
- Measured size and speed per effort are in [TUNING.md](TUNING.md#effort).

## 2. Dividing a series into blocks

Every block records its size (SPEC.md §2), so a series can be divided in whatever way suits it:
- **Fixed size** (`encode_group`, `encode`): dense, regularly sampled data.
  - Blocks of `block_len` samples; the last block holds the rest.
  - The bulk `encode` splits a long series into block groups of `blocks_per_group` blocks (60 of
    1000 by default: one channel-minute at 1 kHz).
- **Explicit sizes** (`encode_blocks`): one flat array of samples and each block's size.
- **Epoch-aligned automatic sizing** (`TimeBlockSizing`, `time_block_sizes`, default for
  `encode_tagged` and `upsert`): picks a single epoch-aligned duration `D` from
  `preferred_durations` (default ladder `1s, 5s, 15s, 1m, 5m, 15m, 1h, 6h, 1D`) whose non-empty
  buckets have median sample count closest by log-ratio distance `|log(median / preferred_size)|`
  to `preferred_size` (default 1,000), subject to `max(bucket) <= max_block_len` (65,535). If even
  the smallest duration exceeds `max_block_len` on a burst, it repeatedly halves `D` in integer
  ticks (`D //= 2`) until buckets fit (falling back to fixed `max_block_len` chunks only when more
  than `max_block_len` samples share an identical tick).

**Short blocks** (at most 8 samples) aren't analyzed:
- they take the finest step (e_fine, §5.1) and order 0 (the quantized values themselves);
- no noise floor, and no part in the target (§5.8);
- the decimal grid (§5.3) is still chosen as for longer blocks, against the finest step: it
  needs no analysis, so short blocks of decimal data stay bit-exact;
- no scaled grids (§5.4): too few samples to gain from them;
- non-finite values in them are still coded exactly.

**Summary statistics.** Per block the encoder also returns `lo = min(x)`, `hi = max(x)` and the
mean, over the finite samples.
- They come free with encoding: min and max size the grid, and the sum is the non-finite check.
- The caller may store them as index columns. Decoding never uses them.
- An empty block's are NaN.

**Any finite block encodes**, from ranges of a few subnormals (2^−1074) to ranges past 2^1023,
where `hi − lo` itself overflows (§5.1, §5.5, SPEC.md §5).
- Each extreme costs one decision per block; ordinary blocks take the plain formulas.

## 3. Non-finite values

The format stores a 2-bit code per non-finite sample (SPEC.md §4). The encoder:
- **Holds values.** Before the block goes through §5, each non-finite sample is replaced by the
  previous finite value (the first finite value, for a leading run).
  - The analysis stages never see NaN or inf.
  - A held run is a zero residual under order 1. Under orders 2 and 3 its start and end each
    leave a residual or two (the slope changes); the order pick isn't made aware of that.
- **Summary statistics** cover the finite samples.
  - A block with none (all NaN, all +inf, all −inf, or a mix) gets NaN for min, max and mean. It
    encodes as a constant 0 (anchor 0.0) that the codes then overwrite.
  - A −0.0 minimum, maximum or mean is reported as +0.0, matching what decodes.
- **Estimates the noise floor from runs of finite samples.** Held runs would bias the estimate.
  - A flagged block uses only the 12th differences whose 13 samples are all finite, and in ρ only
    pairs of such differences (each sum normalized by its own count); with fewer than n/2 of them
    (10% of samples missing at random leaves about 25%), the second differences of finite triplets
    and their gate, as on irregular times (§5.2).
  - Why not join the finite samples across gaps: a regular gap pattern (every third sample
    missing, say) would alternate the time step and look like white noise.
  - Either estimate needs at least n/2 valid differences (500 at n = 1000), else the block keeps
    its full precision.
  - One NaN per block on the noisy test signals costs nothing (noisy-sine 5.42 → 5.41
    bits/sample); skipping the noise floor there would cost 2.5×.
- **Cost:** a block with no non-finite values encodes exactly as it would without the feature.

## 4. Time axis

- **Ordering.** The encoder requires each series to be **non-decreasing** and rejects any
  decrease. Equal consecutive timestamps are allowed. In a multi-series tagged group
  (`encode_tagged`), monotonicity is checked per series (each series starts its own `time_starts`
  chain, so series may overlap and start in any order).
- **The time reference** of an irregular block (SPEC.md §6), with σ² the quotients' variance:
  - the **rounded mean** of the quotients when 3σ² < (mean − min)²: they spread around a center
    (clock jitter);
  - otherwise their **minimum**: they are skewed (gaps, events, deadband logging), and the mean
    would sit away from most of them.
  - Why: zigzagged residuals from the mean are about 2σ. Those from the minimum are
    non-negative, so zigzag only shifts them up a bit plane (plane 0 all zero), and they are about
    √(σ² + (mean − min)²).
- **Group time step (`group_time_step`).** On packing, the GCD q of the block group's stored start
  increases and per-block `time_steps` values (SPEC.md §6); q ≥ 2 stores them divided by q with an
  8-byte trailer (header flags bit 4). It is computed on the body, so an update recomputes it (a
  new block off the seconds drops it; restoring the block restores it, byte for byte). Measured
  on simulated historian archives (`experimental/value/archive_time.py`, a day per group, hourly
  blocks, ns ticks on whole seconds): tank level 577 → 473 bytes a day (−18%), valve 461 → 355
  (−23%), dense tags −0.1 to −0.5%.
- **Time error** (`time_error` = e > 0): each block's ticks are rounded before the analysis
  above, once, from the values given (never again: `upsert` stores new times exactly). The format
  is unchanged.
  - **Which blocks:** a block of at least 3 ticks that isn't exactly regular. A regular block
    stores as cheaply as it can already, so rounding could only move its times (and blocks of 1
    or 2 ticks are regular).
  - **Mean interval** m: the block's span over its intervals, (last − first)/(n − 1). Exact and
    O(1); gaps inside a block stretch it, which only loosens the cap below (the check keeps the
    step honest).
  - **The check** (`check_within_time_error`), applied to every candidate below after it is clamped to the
    block's bounds: no tick moves more than e·m·1.02, and at most one in 20 (5%) moves more than
    e times its own interval, the smaller of the two either side of it as given. The finest 5%
    (unusually close times) may be off by more than e of their own interval, but by no more than
    the others.
    - The 2% slack: a nice e times a nice period is itself a 1-2-5 step (2 × 0.1 × 1 ms), and m
      lands a little either side of a clock's period, so q would otherwise flip between 200 and
      100 µs from block to block.
  - **Candidates**, the first that passes the check is taken:
    1. **The clock before:** if the previous non-empty block (stored, or earlier in the same
       encode) is regular with interval d, and m rounds to d (the same clock, gaps allowed), the
       lattice continuing it: its last tick + k·d, k ≥ 1. The block is then regular on the same
       clock, also when d has no 1-2-5 grid (1001 µs).
    2. **Its own grid:** the largest 1-2-5 × 10^k step q of at most 2·e·m·1.02 if it passes
       (clocks pass there: one try). Otherwise the coarsest step that passes from the step of a
       short interval down: the 3rd smallest positive of the 15 evenly spaced intervals the
       cadence test samples (about the 14th percentile, `JUMP_RANK`), where events and deadband
       logging pass or nearly. The steps between are skipped: on Poisson events one of them would
       sometimes have passed (+0.1–0.7% bytes), but the walk down from the mean's step took about
       five tries a block. Any 1-2-5 step up to a fifth of a 1-2-5 period divides it: a jittered
       clock rounds back onto its own grid.
       - Once a step has failed, each finer one is first tested on the intervals alone, which
         skips steps that can't pass without rounding the block (the result is the same). Two
         ticks I apart round to points a multiple of q apart, so one of them moves by at least
         half of I's distance d to the nearest multiple of q, and its own interval is at most I:
         if d > 2e·I it fails the check. More than 2·(n // 20) such intervals mean more than
         n // 20 such ticks. Ticks within q of the block's bounds (or of the int64 range) are
         left out, since clamping could move them less. On deadband logging this rules out five
         of its seven steps (the first is always tried, the last passes); on Poisson events
         about one step in ten.
       - A step that isn't ruled out is rounded, clamped and checked in one pass, in chunks of
         64 ticks: a failing step stops at the chunk it fails in. So are the lattices in 1 and 3.
    3. **Its own lattice:** a block with a cadence (90% of intervals one scan) still irregular
       after 1 and 2, because no 1-2-5 step divides its period (1024 Hz: 976,562.5 ns; 60 Hz) and
       the rounded intervals alternate, is put on a lattice of its own if that passes.
  - **Phase** φ of a grid: φ + k·q from the epoch, with φ one of ten multiples of q/10 (q/10 is a
    1-2-5 step too, so the times stay on a round grid, and series on the same clock pick the same
    one).
    - Each candidate is scored by the summed distance of 64 evenly spaced ticks to its grid. A
      clock on round times (as historians scan) scores best at 0; a free-running one at its own
      phase.
    - A block keeps the previous block's phase (that of its last rounded tick, if a candidate;
      the epoch's grid, 0, for the first) unless another scores better by more than half a
      step per tick. Two candidates either side of a clock's phase both round it cleanly, and
      noise would otherwise pick between them block by block, leaving the block starts uneven;
      on a noisy clock it would pick a phase a step off. A drifting clock moves on by a step
      once it has drifted about half of one.
    - Quanta of 2^56 ticks or more (over two years in ns) keep the epoch's grid: the integer
      scores would overflow.
  - **Lattice period and origin** (candidate 3):
    - Period: the mean of the intervals within e·m·1.02 of the scan interval (so gaps don't
      stretch it, and one late tick on a clean clock doesn't skew the whole block onto a slightly
      wrong period), rounded to a multiple of the coarsest 1-2-5 step of at most q whose rounding
      drifts by at most a quarter of the largest move over the block (exact for any period a
      1-2-5 step divides, although a jittered clock's mean is a few ns off).
    - Origin: the mean offset of the ticks within a quarter period of the lattice through the
      first tick (neither the first tick's jitter nor a stray tick pulls it), rounded to a
      multiple of q/10 from the epoch.
  - **Rounding:** to the nearest point of the grid or lattice (ties up). The ticks' order is
    checked before rounding, which could hide a decrease.
  - **Order across blocks:** rounding keeps each block in order. Where a
    block's first tick rounded below the ticks before it, the boundary gets a point m between the
    two ticks next to it as given; every earlier tick above m is lowered to it, and the block's
    ticks below m are raised to it (`clamp_block_boundaries`). Every earlier tick was given at or below
    m and every later one at or above it, so no tick moves further than its rounding did. m is
    the block's first rounded tick if the block before moved more (it gives way), else that
    block's last. That takes near-duplicate times across a block boundary where the rate changes.
  - **`update`** rounds the new blocks as encoding does, continuing the clock of the stored
    block before each. A stored block can't give way, so a new block that rounds past a stored
    neighbour (the stored times were rounded too) is clamped to it, raised to the previous block's
    last time or lowered to the next one's start, if its given time is within the larger of the
    two blocks' moves of it (a stored block's: e·1.02 times its mean interval). Re-sending a
    block's original times gives the original block group; larger overlaps are rejected as
    decreases.
  - Measured sizes and times are in [TUNING.md](TUNING.md#time-error).
- **Cost.**
  - A regular series costs only its per-block start, step and reference: about 65 bytes per
    block group of 60 blocks.
  - A gap costs only its own block.
  - Wide-time blocks are rare: in ns ticks with a GCD of 1, a gap of about 2 s or more; in µs ticks
    or on any coarser grid, a gap of over half an hour.
  - Measured costs per clock shape, and the measurements behind the design (the GCD, plain
    deltas, the reference, 32 planes), are in [TUNING.md](TUNING.md#time-axis).

## 5. Encoding one block

### 5.1 Power-of-two exponent

```
L  = 2^B if B < 16 else 65535            # q is stored mod 2^16: it must stay below 2^16
e  = the finest exponent in [−1074, 1023] with  rint(hi · 2^-e) − rint(lo · 2^-e) <= L
     (0 for a constant block, rng = 0)
ps = 2^e                                 # the power-of-two step
```

- rint rounds half to even.
- **The rule counts the levels the snapped grid uses.** The grid is absolute (§5.5): the points
  nearest lo and hi can sit up to half a step outside [lo, hi], so the snapped grid can need one
  more level than the range alone.
- **To compute it,** start from the unsnapped rule and adjust by at most one level:

  ```
  k  = frexp(rng).exponent                 # rng = hi − lo in [2^(k-1), 2^k)
  e0 = k − B;  if floor(ldexp(rng, −e0) + 0.5) >= 2^B:  e0 += 1
  ```

  - e0 − 1 fits only when the snapped grid needs exactly 2^B levels (so only for B < 16);
  - if e0 itself doesn't fit (65,536 levels at B = 16), use e0 + 1;
  - coarser exponents always fit.
- **Never coarser than the unsnapped rule, except at the storage edge.** When the unsnapped rule
  accepts e (round(rng/2^e) ≤ 2^B − 1), the snapped grid needs at most 2^B levels. So the rule
  differs from it only by:
  - one level finer for B < 16, which fixes the fencepost case: a range of exactly a power of
    two, like [1, 2], gets all 2^B steps instead of half;
  - one level coarser for about 1 block in 65,000 at B = 16, whose range is within half a step of
    65,535 steps.
- **It depends on where the block sits on the grid,** not just its range: two blocks with the
  same range at different offsets can get different steps. It is still a function of lo and hi.
- **Wide blocks** (rng ≥ 2^1023, possibly inf): compute e0 from `rh = hi/2 − lo/2` (halving is
  exact) as e0(rh) + 1.
  - That is the same e0 the exact range gives.
  - The snapped count never overflows: lo · 2^−e and hi · 2^−e are each finite.
- **The clamps.**
  - At e = −1074 every double is on the grid, so a block whose finest step would be finer encodes
    losslessly.
  - At e = 1023 (only reachable with few bits on a range near 2^1024), q stays below 3.
- The encoder computes e_fine with B = `max_quantize_bits` and e_coarse with B = `min_quantize_bits`.

### 5.1.1 Escaped outliers

A glitch (an error code such as −9999, an overrange reading, a 1e6 placeholder) stretches its
block's range, and with it every other sample's step: a single −9999 on a 5 ± 0.3 bar signal left
the rest of its second within 0.125 (42 noise σ), a 1e6 one within 5. After the noise estimate (its
clipping shrugs off outliers), a block of at least 16 samples stores such samples apart (code 10b,
SPEC.md §4) when that pays:

```
skip unless the noise floor's exponent is at least 2 under the full range's (else it sets the step)
shortcut: skip if both end intervals of width (L − 1) / (4L) of the range hold over n/16 samples
center = trimmed mean (3 rounds, |x − c| ≤ 4·sqrt(π/2)·mean deviation); candidates beyond 16 robust deviations
take them if: at most n/16; the bulk's exponent and the floor's at least 2 under the full range's;
              the block not already exact at the full range (binary grid 2^e, or a decimal one)
```

The shortcut is exact, not a heuristic: it never skips a block the full test would escape. The
2-bit gain puts the bulk within (L + 1) / (2L) of the range (L the index budget at B bits, 65,535 at
16; each endpoint rounds by at most half a step), so the escaped samples, at most n/16, own an end
gap of at least (L − 1) / (4L) of it, about a quarter. An earlier trigger (the mean within 5% of an
end, or the range over 16 standard deviations) also missed some blocks the test would escape, and
decided decoded data differently from the original whenever escaped values, stored rounded, moved
the mean across its 5% (`tests/test_fixed_point.py`). Tested at the rounding boundaries in
`escapes.rs`.

The block is then quantized on the bulk's range and its escaped samples held (as non-finite ones);
the reported min, max and mean still count every sample. Its noise is estimated again without the
escaped samples: a dropout run can hide the noise from the first estimate, and glitches on both
sides inflate it (−9999 and 1e6 in one block left the rest within 0.000977 instead of 0.000244).

- **Payload:** a float64 at the end of the body. A value float32 holds (an error code: −9999,
  32767, 1e6; ±inf) is kept exact; any other is rounded to the step its block would have had
  without escaping (2^e of the full range at B bits), so no sample decodes worse than before and the
  low mantissa bytes compress away. A run of one value (a 20-second dropout at −9999) stores it
  once: code 11b repeats the previous escaped value.
- **Measured** (`experimental/value/escapes_real.py`): single and two-sided glitches and dropout
  runs keep the rest of their blocks at the clean blocks' precision; 0.01-decimal data with a
  −99999 code decodes exactly again; the codes decode exactly. Spikes in noise whose floor already
  sets the step aren't escaped. No signal of the realistic corpus changes. Encode: +0.1–0.2 µs a
  block, more only on blocks the shortcut doesn't skip (the exact shortcut, 2026-11-29: +0.04 µs a
  block on the realistic corpus over the earlier trigger, +0.09 µs on outlier-heavy blocks, the same
  bytes on the corpus; 19% of corpus blocks pass it to the full test). On the public datasets
  (2026-11-30), 17 of 470 series × configuration results grew: blocks the old trigger skipped,
  mostly UCI AirQuality's −200 missing-value codes, now escape them, and the rest of each block
  takes the finer step: +2.8–19% bytes (AirQuality AH +3.3% at the default params), with RMSE
  15–40% lower and the max error unchanged. Kept: escaping is decided by the full test alone.
- ±inf are escaped values too (the 2-bit code has no room for both signs and an escape).

### 5.2 Noise floor

Runs when the noise floor f is on (`noise_floor_sigma` > 0), rng > 0 and the block has at least
128 samples.

**What the floor is.** The spectral density of the block at the top of its band, where that band
is flat: there it is a white noise of some σ, and the step is at most f·σ. At 1 kHz that is
usually the sensor's noise; at one sample a minute it is how much the process moves between
samples. Either way the added error (white, f·σ/√12 RMS at most) sits 20·log10(√12/f) ≈ 23 dB
under the signal's own spectrum at every frequency where that spectrum is at or above its top
band: steps, ramps, transients and oscillations keep their shape, and what goes is detail that
couldn't be told from the finest-scale variation anyway.

```
d     = 12th differences of x (taps C(12, j)·(−1)^(12−j)), minus their mean   # n − 12 of them
split d into W = max(1, n_d // 256) windows of n_d / W differences each
per window: mad = mean |d|; twice: mad = mean of |d| over |d| <= 4·sqrt(π/2)·mad  # clipped
            sd_w = sqrt(π/2)·mad;  clip the window's d to ±4·sd_w
σ     = min(mean_w sd_w, min_w sd_w / 0.75) / sqrt(C(24, 12))               # sqrt(2,704,156)
ρ1    = lag-1 autocorrelation of the clipped d;  ρ2 = lag-2 autocorrelation
decays = max |ρ_L| over L = 20..23 < max(0.25, 8/sqrt(n_d))                 # noise, not a tone
gated = ρ1 / (−12/13) > 0.9  and  |ρ2 / (C(24, 10)/C(24, 12)) − 1| < 0.2  and decays   # white: −0.923, 0.725
if not gated:                                       # an anti-alias filter's stopband, a tone, or signal
    for band b = 0.375, 0.25, 0.125 of the sample rate:
        h_b = (12th-difference taps · cos(2π(0.5 − b)j)) convolved with (1, −4, 6, −4, 1)   # 17 taps
        σ_b = robust spread (as above) of h_b * x over ‖h_b‖
    take the first b whose output decays (as above) and σ_b ≤ 1.25·σ_(next band): σ = σ_b, gated
if gated:
    σ1 = robust spread (as above, around a trimmed mean) of the first differences on 8 evenly
         spread windows of 32, over sqrt(2)
    σ  = min(σ, 1.25·σ1)
    e  = max(e, floor(log2(f·σ)))
    m  = 1.02·max(1, sqrt((1 + f²/12) / (1 + 1/192)))               # 1.02 for f ≤ 1/4
    if f·σ < m·2^e and every sample is a multiple of 2^(e−1):  e = e − 1    # decoded data: fixed point
e = min(e, e_coarse)                                                # min_quantize_bits is hard
```

On a block with irregular times (not all intervals equal), first:

```
Δ_i   = t[i+1] − t[i]
c     = the median of Δ_i at i = k·(n−2) // 14 for k = 0..14              # the scan interval
one_scan_i = c/2 < Δ_i < 3c/2                                             # in integers
if fewer than 90% of the Δ_i are one scan: no floor
d_i   = sqrt(6)·(b·x[i] + a·x[i+2] − (a + b)·x[i+1]) / sqrt((a + b)² + a² + b²)   # a = Δ_i, b = Δ_{i+1}
        only where one_scan_i and one_scan_{i+1}; at least 254 of them, else no floor
σ, ρ1 as above on these chords (gain sqrt(6), white ρ1 = −2/3); gated = ρ1 / (−2/3) > 0.9
```

On a regular block with non-finite samples, the 12th differences of windows of 13 finite samples,
while at least half of the windows are; with denser gaps, second differences of finite triplets
(the chords' gate). Irregular times keep the chords: a 12th divided difference is costly and
sensitive to jitter, and a jittered clock's slope must cancel.

- **Times are given, or the samples are evenly spaced.** Without times the encoder assumes a
  regular grid. A block group of irregular samples (an archive exported without its time column)
  should be stored with its times, or with the noise floor off.
- **Irregular times: only blocks with a cadence, and consecutive scans only.** A historian's
  swinging-door (SDT) or deadband archive keeps only the points a straight line or the last value
  can't predict, so its points look like white noise without being noise: on the simulated
  archives of [sdt.html](https://gboyer.github.io/fluxcode/report/sdt.html) the plain estimate put
  σ at 4× the sensor's. One that kept nearly every scan is the sensor's raw samples. The rule is
  all or nothing: an unanticipated spread of intervals gets no floor rather than a wrong one.
  - The scan interval is the median of 15 evenly spaced intervals. Where 90% of the intervals are
    one scan, so is that median, wherever the gaps and two-scan intervals fall. A mean would sit
    between one and two scans: the mean of the two lowest occupied octaves passed exact 1×/2×
    mixes that kept 40–60% of scans. Where the samples miss the cadence (gaps aligned with their
    stride), the window misses too and the block gets no floor.
  - ±50% separates one scan from a skipped one (2×). Measured on blocks that kept every scan:
    jittered times up to ±20% uniform, sd 15% Gaussian or a 10% mean receive delay keep the floor
    on every block. At the edges (±30%, sd 20%, a 20% delay) a block whose 15-sample median lands
    off center loses it; beyond (±40%, sd 25%, a 30% delay) every block does.
  - Up to 10% of intervals off the cadence keep the floor: gaps (an outage is one interval),
    dropped scans, near-duplicate times. Anything sparser gets none: SDT or deadband archives
    that kept up to about 87% of scans, scans dropped at random or every 8th, events
    (exponential intervals) and mixes of one- and two-scan intervals.
  - It applies to an explicit f as to the default, so the noise floor is safe on data whose shape
    the caller doesn't know.
  - The difference is the middle sample's from the line through its neighbours, scaled to a
    regular second difference's variance on white noise (6σ² for any intervals), so a slope
    cancels across unequal intervals. On equal intervals it is the plain second difference.
  - Consecutive scans in a swinging-door archive are the ones that broke the line: σ measured on
    them reads about 1.3× the sensor's on the simulated archives, so the step there is up to
    f·1.3σ, on archives that kept at least 90% of scans.
  - A scan of 1–2 ticks is ambiguous (a 1.5 s scan in whole seconds gives intervals 1, 2, 1, 2,
    as a 1 s archive that dropped a third would) and gets no floor.
  - Regular blocks take the plain path: the same steps as without times.
- **Windows.** Noise that varies within a block (a quiet stretch, then a noisy one) gives one
  blended estimate over the whole block, which would coarsen the quiet part past f·σ of its own
  noise. Each window of 256 or more differences gets its own estimate (a block of under 512
  differences is one window). σ is their mean, unless the quietest is below 0.75 of it: then the
  quietest over 0.75, at most 4/3 of the quiet part's noise.
  - The plain minimum would be biased by the number of windows: on steady white noise it read 5%
    low over 3 windows (1,000 samples) and 18% low over 255 (65,536), a step one level finer on
    7% and 28% of blocks. Over up to 255 windows the quietest never measured below 0.77 of the
    mean, so steady noise takes the mean, unbiased.
- **Why 12th differences.** Their kernel, (2 sin πf)^24 / C(24, 12), reads the spectral density
  near half the sample rate and hardly anything below a third of it (2·10⁻⁵ of a tone's power at
  0.2 of the rate, 0.03 at 0.28): a busy signal (a motor's 60 Hz with harmonics, a gearbox's mesh
  and resonance, colored turbulence) leaves the white noise under it readable. Second differences
  saw the signal too, so their gate failed and those blocks kept the B-bit step: 30–53% larger on
  the realistic signals of `experimental/value/` (motor current, flow, a thermocouple, an
  accelerometer).
- **What the gate separates,** by ρ1 as a share of white noise's (−12/13):
  - white noise, and anything flat at the top of the band, passes: measurement noise, colored
    noise whose spectrum flattens there, a random walk (whose top band is a white noise of σ_e/2,
    so it is floored at that: σ_e/8 at f = 0.25);
  - a clean tone below about 0.39 of the sample rate fails (its differences alternate with
    ρ1 = cos 2πf), as do smooth signals, whose 12th differences are rounding noise far under the
    B-bit step anyway.
  - The lag-2 check rejects a tone at 0.4–0.5 of the rate (a toggle every sample or few), which
    the lag-1 test alone passes; the decay test (below) rejects the rest, a tone near 0.44 where
    the kernel peaks included.
- **Anti-alias filters and lower bands.** A sigma-delta DAQ's decimation filter keeps the band
  flat to about 0.45 of the sample rate and removes the rest: the top band is then its stopband,
  and neither the 12th nor the second differences found the noise (white noise cut at 0.25–0.45
  stored at full precision, +90–110%; main had the same gap). The noise plateau is below the cut,
  so three lower bands are tried, highest first; white error in an empty stopband is harmless
  (as if the filter leaked). They take a band whose output decays like noise and whose level
  isn't over 1.25× the next band's (the spectrum may fall toward the top, not rise into the band).
  Cut at 0.25–0.48 the floor reads 0.45–1.0 of the passband density (conservative, below 0.4);
  the gearbox accelerometer through a 0.45 filter (`accel-sigma-delta`) 13.7 → 6.5 bits/sample.
  Only blocks whose top band fails pay for the bands (about 3 × 1.4 µs), and not those whose top
  band reads under 1/256 of the smallest σ that could coarsen their step: a stopband reads over
  1/125 of its passband even cut at a quarter of the rate, while a clean signal's top band is its
  rounding (a clean sine would otherwise spend 10 µs there).
- **Early exit.** A block whose first 128 12th differences read (plain mean deviation, which
  outliers only raise) under 1/1024 of the smallest σ that could coarsen its step has no noise that
  could matter, in the top band or under it: its estimate stops there. Clean blocks (float rounding
  in the top band) take 0.11 µs instead of 1.6; others pay +0.1 µs. Same bytes.
- **The decay test.** White noise through a kernel of 13 or 17 taps is uncorrelated at lags 20–23;
  a tone stays correlated at every lag (|ρ| 0.7–1, against 0.05–0.07 for noise on 1000 samples).
  It rejects the tone near 0.44 of the rate that the lag-1 and lag-2 tests pass (the kernel's
  peak), and guards the lower bands, where a tone at a band's center would look like its noise.
- **The first differences' cap.** Steps a few samples apart (a square wave of period 20, a
  staircase) put a burst into every window of 13 samples, so the 12th differences read them as
  noise of about 0.15 of the step; first differences see each step once and the clipping drops
  it. On white noise the two agree, and a random walk, a slope or a tone raise only the first
  differences, so the cap binds only when it reads at least 20% lower. Their mean is trimmed:
  the steps' imbalance would offset it. Measured on noisy square waves of periods 6 to 1000 at
  off-grid levels: every one keeps its error within 0.16σ of its noise (main's estimator kept
  them at full precision).
- **Effect.**
  - The step stays a power of two, so edit stability and the format are unchanged. The decoder
    doesn't know or care.
  - Added error is at most f·σ/√12 RMS (half that on average, because of the power-of-two floor)
    on top of noise σ.
- **Scaling.** The estimator runs on x scaled by the power of two that brings the range into
  [½, 1).
  - That's exact, so σ and ρ are unchanged.
  - The differences and their squares then can't overflow near 1e308 or underflow near 1e−300.
    Without it, noise at 1e300 would never gate, and a block at 1e−300 would divide by zero.
  - If every clipped square underflows anyway (differences below ~1e−154 of the range), the block
    isn't gated.
  - For ranges beyond 2^±1000, whose scale factor would overflow, the scaling is applied in two
    steps, the first outside fastmath so LLVM can't fold them.
- **f is effectively rounded down to a power of two** relative to σ: the step is
  2^floor(log2(f·σ)), so f values within a factor of 2 can give the same step (0.3 behaves like
  0.25).
- **On gated blocks `max_quantize_bits` stops mattering** whenever f·σ exceeds the finest step:
  for f ≥ 0.01 on the measured noisy signals at B = 16.
  - f alone sets their size, down to the `min_quantize_bits` clamp.
  - A noisy block's noise-floor step spans range/(f·σ) steps: ≈ 230 (about 7.8 bits) on the
    noisy sine at f = 0.25. A minimum above that would override the noise floor.
  - The default minimum of 6 bits costs ≤ 1% on the noisy test signals.
- **Why 128 samples.** On shorter blocks a single clean step or spike is most of the 12th
  differences: at 64 samples a step of 10 read σ = 0.004, at 32 samples 0.78. From 128 up such
  shapes read far under the B-bit step (σ ≈ 1e−9 on a clean step), and white noise passes the
  gate 92–100% of the time. (Second differences needed 256 to tell a random walk from white noise.)
  Fixed time buckets often hold that few: the slow 1 s tags in 4-minute blocks of 240 average
  5.0 → 3.6 bits/sample (white noise 15.7 → 5.3, pH 14.0 → 6.0, motor current 9.3 → 5.3).
  Irregular times keep 254 one-scan triplets: their chords' gate still separates random walks.
- **Re-encoding decoded data** (a merging `upsert`) computes the noise floor again
  from the merged block: kept samples, now decoded, plus the new ones. Nothing is reused, as when
  encoding from scratch.
  - Quantizing adds white noise of variance s²/12 with s ≤ f·σ, so σ can rise by at most
    √(1 + f²/12) − 1: 0.26% at the default f = 1/4, 4.1% at f = 1, 15% at f = 2. The estimate also
    moves by a little either way.
  - The step 2^floor(log2(f·σ)) only changes when f·σ sits within that much of a power of two,
    and then by one level, once.
  - Measured over 5 decode/re-encode rounds of 300 noisy 1000-sample blocks (all gated): σ of the
    decoded data averaged 1.0002× the original (at most 1.008×). 8 blocks went one level finer on
    the first round, and none changed after.
  - Finer is exact on the snapped grid (§5.5). Coarser would round once more, so a block whose
    f·σ is within m past a power of two (2% at f = 1/4, scaled with the rise above: a fixed 2%
    left 0.5% of blocks at f = 1 and 6% at f = 2 one level coarser on re-encode) and whose samples
    all lie on the grid one finer keeps
    that grid: decoded data is then a fixed point (a random walk of σ_e = 1 sits at 0.4999 of a
    boundary on some blocks).
  - A merged block can also cross 128 samples, which switches the noise floor on or off between
    updates, with the same two cases.
- **The gate is per block and all-or-nothing.** Per-sample variants (full precision kept at
  spikes) cost 20–35% more for an error already below the noise on the spike ([REPORT.md §11](../experimental/REPORT.md#11-power-of-two-quantization-the-signewton.codec-design)).

### 5.3 Decimal detection

Runs when `grids` is decimal or rational and rng > 0, after the noise floor, with `ps` the (possibly
coarsened) step. It finds the coarsest decimal step 10^p that is coarser than `ps` and that every
sample sits on:

```
tol = ps / 4
for p = min(floor(log10(rng + 2·tol)), 22) down to max(the smallest p with 10^p > ps, −22):
    s = 10^-p                                        # exact integer when p <= 0
    if all |x[i]·s − floor(x[i]·s + 0.5)| <= tol·s  (for every i)
       and max(|lo|, |hi|)·s < 2^52:
        use decimal step p; stop
    (a failing candidate stops at its first off-grid sample)
```

- **Never finer than `ps`.** When exact decimals would need more than B bits, or are finer than
  the noise, the block takes the power-of-two grid.
- **Absolute grid.** Values must sit on multiples of 10^p itself, not merely be spaced 10^p
  apart. That is what makes reconstruction bit-exact (SPEC.md §5).
- **Tolerance** is a quarter power-of-two step. The decimal grid is only chosen when every sample
  is within that of it, so its max error is never larger than the power-of-two grid's at the same
  step.
- **The coarsest candidate** counts the tolerance: samples within `tol` of grid points 10^p apart
  can lie rng + 2·tol apart. From rng alone, a block spanning exactly one decimal step whose
  difference rounds a hair under it (672.594568 − 672.594567 = 9.99…e−7) started below its step,
  and at B = 4 missed it (found by `verify`'s decimal check). The extra candidate costs a probe of
  sample 0 at most.
- **Exact powers of ten only:** −22 ≤ p ≤ 22, so 10^|p| is an exact double.
- **Skipped for wide blocks:** no 10^p grid with p ≤ 22 spans 2^1023.
- **Worst-case cost.** A block on a decimal grid except for one sample near its end defeats the
  early stop: every candidate from the coarsest down scans almost the whole block.
  - Encode is then up to ~20% slower ([PERFORMANCE.md](PERFORMANCE.md)).
  - Real data rarely looks like this, so it's noted rather than guarded against.
  - If it shows up, probing a few spread-out samples before each full scan would bound it.
- **A coarser power-of-two grid wins.** Values on a coarse power-of-two grid are also on finer
  decimal ones: 0.25 on 0.01, multiples of 4 on 1. Those indices carry the odd factor (× 25),
  which bit planes can't absorb (+34% on a 0.25-grid walk). So once a step p is found:

  ```
  c = the smallest exponent with 2^c > 10^p
  if every x[i]·2^-c is an integer:                  # exact: |x[i]| / 10^p < 2^52
      e = c + the trailing zero bits common to every x[i]·2^-c
      use the power-of-two grid of 2^e instead       # it holds the block exactly
  (stops at the first sample off the 2^c grid: sample 0 for ordinary decimal data)
  ```

  - The grid is the coarsest power of two holding the block: its indices are compact, and it
    decodes exactly. It is coarser than `ps` and than `e_coarse`, which only bound lossy steps.
  - Measured against the indices' zero low bits at `ps`, the compact grid is smaller on most
    binary-grid data (−1% for multiples of 4 rather than +7%), but not all: near-constant blocks
    (three levels of 0.5) are 6% larger than with zero bits, as the exponent varies from block to
    block (experimental/grids).
- **A block exactly on its planned power-of-two grid stays there** when the decimal grid would
  move it. Decoded power-of-two data are exactly on 2^e, and when they have few distinct values
  (a short block, or a few levels at 4 bits) they can all fall within the quarter-step tolerance
  of some 10^p grid by chance; snapping them would move them again on every re-encode. So when
  every x[i]·2^-e is an integer and some x[i] isn't the double its decimal index decodes to, the
  block keeps 2^e. One pass, stopping at the first sample off 2^e (sample 0 for ordinary decimal
  data); skipped when p ≥ 0 and e ≤ p + 1, where a sample on 2^e and within 2^e / 4 of a multiple
  of 10^p is on it (both are multiples of 2^min(e, p)): integers never pay for it.
- **Short blocks choose the same way** (the same function as longer blocks, against the finest
  step).
- **Other steps** (0.2, 0.05, ADC counts in engineering units, thirds) are scaled grids (§5.4),
  at `grids` rational; at decimal, 0.05 data takes 0.01 and the others the power-of-two grid.

### 5.4 Scaled grids

A **scaled grid** is N fine points of B^p / D (SPEC.md §3): (K0 + N·q)·B^p / D. The encoder finds
one two ways, after the block has its decimal or power-of-two grid (§5.3, §5.5).

**The index gcd** (`grids` rational). N = the gcd of the block's indices q on its own grid:

```
N = gcd(q[0], …, q[n−1])                          # stops as soon as it is 1
if N > 1 and a sample isn't exactly on its grid:  N = 1   # rounded indices share N by chance
decimal grid:      N > 1: step N · 10^p, q /= N   (a p > 0 folds into N at p = 0, if N · 10^p < 2^16)
power-of-two grid: t = the trailing zero bits common to N and the anchor's index K
                   e += t, K >>= t, N >>= t, q >>= t               # coarser, still absolute
                   N > 1: step N · 2^e, q /= N, K0 = K             (if −1022 <= e <= 970)
```

- **Lossless.** The block's values are those of its grid: only the indices shrink. N·10^p holds
  0.05-grid data (N = 5) and °F from 0.1 °C (0.18, N = 18, on 0.01); N·2^e an ADC's 10 V / 4096
  (N = 5) or odd integers.
- **Zero low bits are nearly free in bit planes; odd factors aren't**: 0.05 data on 0.01 is 19%
  larger, 1/3 on 2^e 49% (experimental/grids). So the power of two goes into the exponent while
  the grid stays absolute (no `grid_scales` entry), and only the rest into N.
- **Cost.** It stops at the first index the gcd doesn't divide: a few samples on ordinary data.
  A block whose gcd survives reads every index (a mask while it is a power of two, then one
  branch-free OR of the rest), about 0.6 µs per 1000 samples.
- **Exceptions** (constant blocks, unfinite snapped anchors) and blocks of up to 8 samples keep
  their grid.

**The rational search** (`grids` rational). A power-of-two block with N = 1 (no decimal grid,
no common factor) is searched for a step S = N / D · B^p coarser than ps = 2^e that holds every
sample within ps / 4, the tolerance of decimal detection:

```
seed  = the approximate gcd of the prefix's differences (64 samples)     # each within 2 tol of a multiple
        Euclid on reals, remainders to the nearest multiple; one between 2 tol and ps proves
        there's none: reject (a continuous block takes a few differences)
seed  = least squares on the prefix (k tracked from differences)
        reject if the prefix drifts from it (a smooth ramp: no finer step fits either)
for S0 = seed / m, m = 1 … 16:                                           # the prefix may share a factor
    windows of 64 at the end and the middle: drift rejects, a difference off S0 tries the next m
    k[i] = k[i−1] + round((x[i] − x[i−1]) / S0)                          # robust to a slightly-off S0
    a, S  = least squares of x − x[0] on k; every |x − x[0] − a − k S| <= tol, else the next m
u     = 2 · (largest residual + 1 ulp) / largest |k|                     # S's uncertainty
for B = 10, then 2, with B^p <= S < B^(p+1):
    N / D = the smallest-denominator fraction within u / B^p of S / B^p  # continued fractions; D, N < 2^16
    (a decimal p > 0 folds into N); use it if every sample is within tol of the grid (exact check)
```

- **N and D together.** The search finds the real step first; continued fractions give N / D in
  one go. Taking the simplest fraction within S's uncertainty, not the closest one, keeps a
  long-block fit (16000 / 13107 · 2^−7 for a 4–20 mA loop's 250 kPa / 26214) from being replaced by
  a nearer fraction of larger D that the exact check would then reject.
- **The fine grid is absolute,** so a block's minimum needn't be a multiple of the step: the
  offset of a calibration (−3.21 + 0.0137·c: N = 137, D = 100 on 10^−4) is in K0. An arbitrary
  float offset isn't (a float anchor would give up exact decoding): those blocks stay on 2^e.
- **Each block on its own.** Nothing carries over from the block before. Trying the previous
  block's grid first would spare about 2 µs per block on data with a hidden grid (and skipping a
  step the previous block couldn't rationalize, 2.5 µs on a float gain like 0.013712345678), but
  wasn't worth the state it adds between blocks. This is a simplicity choice, not a guarantee
  (§6).
- **Cost** (`fit_rational_step` alone, single thread, per 1000 samples, against 4–6 µs to encode a block):
  0.03 µs to reject a random walk, about 0.2 µs on a smooth ramp, 2.8 µs to fit a hidden grid;
  the index gcd 0.08 µs on ordinary data, 0.16–0.7 µs when its gcd survives the block. Whole
  encodes (bench/RESULTS.md, the hidden grids after each table's total): +0.13 µs per block (+3%)
  on the 15 ordinary signals against `grids="decimal"`; −0.13 µs on a 0.05 grid and −0.50 µs on
  thirds, which no longer go through the noise floor's lossy grid, and +6.6 µs (+124%) on ADC
  counts of 10 V / 4095.
- **Skipped** for wide blocks, subnormal steps (e < −1022) and blocks of up to 8 samples.

### 5.5 Quantize

```
power of two:  K    = rint(lo · 2^-e)              anchor = K · 2^e
               q[i] = rint(x[i] · 2^-e) - K        (rint: round half to even)
decimal:       K0   = floor(lo · 10^-p + 0.5)       anchor = K0
               q[i] = floor(x[i] · 10^-p + 0.5) - K0
```

- **The power-of-two grid is absolute:** its points are the multiples of 2^e, and the anchor is
  the one nearest the block's minimum (it is **snapped**).
  - Every power-of-two grid is then a subset of the finer ones.
  - So re-encoding decoded values on the same or a finer step returns them bit for bit, wherever
    the block sits and however its minimum moved. That bounds the error of repeated updates (§6).
- **One rounding for K and q.** The minimum maps to exactly K, and rounding is monotonic, so
  q = 0 at the minimum and q ≥ 0 everywhere.
  - With different roundings for the two, a minimum exactly halfway between grid points would get
    q = −1, which wraps to 65,535 and decodes as the maximum.
  - Decimal grids share one rounding between K0 and q too.
- **Ties to even.** Raw data almost never has exact ties, but decoded data re-encoded one level
  coarser does: half its values sit halfway between the coarser grid's points.
  - Rounding them all up would shift the block up by a quarter of the finer step on average.
  - Decimal grids can't have ties: detection only accepts samples within a quarter step of the grid.
- **Exact arithmetic.**
  - x · 2^−e is a power-of-two scale: it can't overflow for a sample of a block whose step is 2^e,
    and where it underflows the index is 0 either way.
  - For e < −1023, where 2^−e overflows, scale by 2^1023 and then by 2^(−e−1023), both exact.
  - If |x · 2^−e| ≥ 2^52, x is already a multiple of 2^e and rint leaves it alone.
  - The difference of two nearby integers held in floats is exact.
- **Exceptions: anchor = lo,** q[i] = floor((x[i] − lo) · 2^−e + 0.5):
  - a constant block (rng = 0): e = 0 is only a placeholder there, and snapping would round the
    value to a whole number;
  - a snapped anchor that isn't finite (K · 2^e beyond ±DBL_MAX). There e ≥ 1008, and x − lo may
    overflow, so it is evaluated at half scale, `floor((x/2 − lo/2) · 2^(1−e) + 0.5)` (halving is
    exact, so x/2 − lo/2 rounds exactly as (x − lo)/2).
- **Range:** in both grids 0 ≤ q[i] ≤ L ≤ 65,535 (§5.1), and q = 0 at the minimum.
- When decimal detection succeeds, its candidate pass has already computed these q; they are reused.
- A scaled grid (§5.4) divides these q by N, or takes the rational search's own.
- **An unsnapped anchor from another writer** decodes correctly (SPEC.md §3, §5). Updating such a
  block costs at most half a step on its first straddling update; the bound of §6 holds from then
  on.

### 5.6 Order

For each k in `diff_orders`, compute the variance of the k-th differences of q within windows: the
whole block if n ≤ 256, else 8 windows of 32 samples starting at w·(n − 32) // 7 for w = 0..7
(each window's own differences, 32 − k of them; no padding):

```
v_k = (m·Σd² − (Σd)²) / m²,   d = the windows' k-th differences,   m = 8·(32 − k)
order = the k with the smallest v_k; ties go to the lower order
```

- Sums are exact integers (int64).
- The order only has to be *a* valid choice: the decoder reads it from the block group.
- **Spread windows, not the first 256 samples.** A block that changes part way (a servo move after
  a dwell, a batch ramp, a compressor starting) was judged on its start. The same 256 samples
  spread over the block pick as well as the whole block does: on the realistic corpus of
  `experimental/value/`, 1.7% smaller for fast signals and 6% for slow (1 s, hourly blocks:
  batch −13%, compressor −8%, a servo −13%), at the same cost.
- Variance over the whole block picked no better; a clipped variance or mean absolute deviation
  instead of the variance changed the total by under 0.1%.

### 5.7 Residuals

The block's indices so far run from 0 (its minimum) to m ≤ 65,535. They become signed indices
around a reference index c, and the anchor moves to c (SPEC.md §5):

```
c = round(mean of q within 3 mean absolute deviations of mean q)  for order 0;   c = q[0]  for orders 1–3
c = clamp(c, max(0, m − 32767), min(m, 32768))         # every q − c in [−32768, 32767]
q = q − c;  anchor: power of two (k + c)·2^e, k = anchor / 2^e;  decimal K0 + c;  scaled K0 + N·c
```

then the residuals of the order picked in §5.6, mod 2^16 and zigzagged, as specified in SPEC.md §5.

- **Why.** An order-0 block's residuals are its indices, and from the minimum they sat at an
  offset of their own in each block, which a block group's zstd Huffman tables see as a mixture:
  centered, every block's distribution sits at 0. On the realistic corpus of
  `experimental/value/`: fast −1.5%, slow −2.9% (slow motor current −11%, a quiet tank level
  −18%, a load cell −10%, a servo's dwells −19%, the pyrometer −23% with the floor). For orders
  1–3 the first residual becomes 0, moved into the anchor.
- **Trimmed:** spikes pull a plain mean off the bulk of a block (impulses, the pyrometer: about
  1% each).
- **Blocks wider than 2^15 steps** can't put c at the first sample: c moves just enough for
  every index to fit, and the first residual is the rest (the 16-bit `quadratic` 0.24 → 0.32
  bits/sample).
- **Exactness.** A power-of-two anchor moves to the grid point (k + c)·2^e when k is an integer
  under 2^52; an unsnapped anchor (near ±DBL_MAX, e ≥ 971) moves only as far as the 16 bits
  require, at half scale, an exact sum there. An integer anchor moves by c grid steps, between
  the minimum's index and the maximum's, so it stays under 2^52.
- **Cost:** one pass for the maximum and the mean, one to subtract c: 0.13 µs per 1000-sample
  block. Decoding reads each index as int16, one operation per sample.

### 5.8 Per-block-group target

Runs when `target_bits_per_sample` = t is set, after every block of the series has been through
§5.1–5.7. In a multi-series tagged group (`encode_tagged`), the budget is applied **per series**
independently rather than pooled across the group, so every series still decodes bit-for-bit
identically to encoding it alone and a noisy channel cannot consume another series's bit budget.

**Estimate.** Each block's size is estimated from its residual by the **class entropy**. With L(u)
the bit length of the zigzagged residual (0 for 0):

```
h_b = −Σ_L p_L·log2 p_L  +  Σ_L p_L·max(L − 1, 0)      # entropy of L, plus the bits below the leading 1
```

**Budget.** It covers the analyzed blocks (more than 8 samples), each weighted by its size n_b, with
N their total samples.
- If Σ_b n_b·h_b ≤ t·N, nothing changes.
- Otherwise:

  ```
  e_b     = the block's planned exponent (§5.1–5.2), also on an exact coarser grid (decimal, scaled)
  h_b     = the class entropy of the block's residuals at e_b:
            step = M · 2^e_b, M an integer (power-of-two grids, 10^p with p >= 0, N · 2^e): of M · q
            otherwise (10^p with p < 0, other scaled grids): h + log2(step / 2^e_b) · (1 − zero share)
  give_b  = min(round(max(h_b − 1, 0)), e_coarse_b − e_b)        # whole bits block b can give
  k       = the smallest k ≥ 1 with Σ_b n_b·min(k, give_b) ≥ Σ_b n_b·h_b − t·N   (k ≤ 16)
  k_b     = min(k, give_b)
  blocks with k_b > 0: redo §5.3–5.7 at e_b + k_b; keep the result only if its h_b went down
  ```

- **Expensive blocks end up at equal precision.** Coarsening a block by one bit saves about one
  bit per sample while its estimate is above ~1 bit/sample, and little after that. Cheap blocks
  (which would save almost nothing) aren't touched.
- **"Keep only if h went down"** stops the cap from trading a decimal grid for a coarser
  power-of-two grid that costs more (a 0.01-grid sine: 2.64 → 3.01 bits/sample without it).
- **One base for every block: the planned exponent,** with h_b in the same units. A block on an
  exact coarser grid (decimal, or the index gcd's, or a scaled grid) is budgeted as the indices it
  would have at e_b, which are M · q, exactly what the encoder stored before the index gcd: so
  the cap coarsens it as it coarsens any block, and coarsening within its grid changes nothing
  and is rolled back.
  - Counting from the stored grid instead coarsens decoded data again on every encode: it is
    exactly on the coarsened grid, which decimal detection or the index gcd recovers. Budgeting
    compact indices from the planned exponent instead never reaches past the grid: the cap does
    nothing (a 0.25 walk at 7.54 bits/sample whatever the cap).
  - Decoded data then re-encodes to itself as it did before the index gcd. The soft cap itself is
    not exactly idempotent: in a fuzz of random block groups with a target (about 300 per seed,
    from subnormal to near-DBL_MAX values, grids and gaps), 1–4 move on re-encode, against 1–6
    before scaled grids.
- **Cost.** zstd never runs in the loop. Blocks the cap coarsens are quantized a second time;
  without a target every block is quantized once.
- **It's a soft cap, and t ≥ 6.**
  - The estimate is within ~0.5 bits/sample on noise-like data, and high on signals zstd
    compresses by repeats (chirp 11.9 vs 7.8, quadratic 5.5 vs 0.2).
  - At small targets it coarsens blocks that were already cheap, and can make them larger (the
    quadratic: 0.21 → 0.54 bits/sample at t = 2).
  - The target is meant to cap unexpectedly high usage, so t must be at least 6, where the
    quadratic's estimate is under budget.
  - Supporting lower targets would need a check of the actual compressed size (currently enforced
    at `MIN_TARGET_BITS = 6.0` in `signewton/codec/_types.py`).
  - Validate on real data (`bench/estimate.py`).
- **In `update` and `upsert`** the cap applies to the re-encoded blocks only, with a
  budget of t × their samples.

## 6. Guarantees

- **Max error ≤ half the step used = 2^(e−1)**, up to one rounding of the sample's magnitude.
  - **Always ≤ max(range / (2^min_quantize_bits − ½), `absolute_tolerance`)**, whatever the noise
    floor or the target does: range/63.5 (1.6% of the block's range) at the default of 6 when
    `absolute_tolerance = 0`. The ½ is from the exponent bump in §5.1. At 16 bits the divisor is
    65,535 instead of 65,535.5: the index budget is 65,535 steps there, not 2^16, so the snapped
    step's half step is only bounded by range / 65,535 (0.0008% looser; found by fuzzing,
    2026-11-30, with `signewton.codec.verify` and the docs both stating the ½ form).
  - Blocks at `max_quantize_bits` (neither noise floor nor target applied):
    ≤ max(range / (2^max − ½), `absolute_tolerance`) (range / 65,535 at 16 bits), about 2^−max
    of the block's range (0.0015% at 16) when `absolute_tolerance = 0`.
  - Noise-floor blocks: ≤ f·σ/2, in the signal's units. This is not bounded relative to the
    range: a block that is all noise has a range of only a few σ.
  - Decimal grid: exact, or within `tol` = 2^e/4 if the samples were within tolerance of the grid.
  - Scaled grid: exact on the index gcd's (lossless on its grid); the rational search's, within
    `tol` = 2^e/4 (exact when the samples are the doubles nearest the rationals).
- **min and max decode within half a step.**
  - Power-of-two grid: the minimum decodes to the grid point nearest it (exactly, when it is on
    the grid, as decoded data always is).
  - Decimal grid: the minimum decodes onto the decimal grid. That's exact for decimal data, but a
    minimum carrying float noise (e.g. 1000.0000000000291 on an integer grid) decodes to the grid
    value (1000.0): an error within `tol`, as for every sample.
  - The `block_min` and `block_max` that encode returns are the samples' own. Callers using them
    as hard bounds on decoded values (for pruning) should allow half a step either way.
- **Decimal data is bit-exact,** unless the noise floor, a target or an `absolute_tolerance` over
  half its step coarsens it: values that are
  decimals of p places (as parsed from text) decode to the identical float64 when
  - the block's range spans fewer than 2^(B−1) decimal steps. Detection needs the power-of-two
    step ps (§5.1, at least range / 2^B, rounded up to a power of two) finer than 10^p, which that
    guarantees; up to 2^B steps it depends on where 10^p falls between powers of two (cents to
    about 0.78·2^B, thousands to 0.51·2^B; integers always, as ps = 1 holds them). Wider blocks
    use the power-of-two grid;
  - the noise floor doesn't coarsen the block (off, under 128 samples, or not flat at the top of
    the band), or does so to a step still finer than 10^p. There ps becomes 2^floor(log2(f·σ))
    (§5.2), which reaches 10^p once σ is between 1/f and 2/f decimal steps (4–8 at f = 0.25; 6.25
    for cents). σ is white noise's, or a random walk's σ_e/2: a decimal walk whose steps are
    8–16 decimal places or more is floored too. Those blocks are stored like any noisy block, within f·σ/2: their last digit is noise,
    and keeping it would cost +12% at 12 steps of σ, +42% at 25 and +82% at 100 (cents in blocks
    of 1,000). `noise_floor_sigma=0` keeps decimal data exact;
  - there is no `target_bits_per_sample` (§5.8 may coarsen any block).
  - float32 rounding artifacts are intentionally lost: a decimal stored as float32 upstream
    decodes as the decimal itself, when the float32 rounding is within a quarter of the block's
    power-of-two step (the detection tolerance, §5.3). A narrower block doesn't detect the
    decimal and encodes the float32 values like any other data.
- **Data on a scaled grid is bit-exact** when it is the doubles nearest (K0 + N·q)·B^p / D (thirds
  as k / 3, ADC counts as 10·c / 4095) and the rational search finds the grid; computed as a float
  product (c · (10 / 4095)) it decodes within a few ulps.
- **Decoded data is a fixed point:** decode(encode(y)) = y for any decoded y (with a target, nearly
  always: §5.8). The block group bytes
  are identical from the second encode on.
  - Known exceptions for a plain re-encode, found by fuzzing (2026-11-29) and kept as strict
    xfails in `tests/test_fixed_point.py`: the noise-floor step can double (quantizing adds
    variance, so f·σ just under a power of two crosses it; 1 of 20,000 random noisy blocks at
    the default params in testing); a decimal or scaled grid fitted with help of samples it then
    moved isn't found again; and blocks whose range overflows float64. Every case stays within
    the error bounds above. `upsert` doesn't re-decide these blocks (it holds their decisions,
    below), except for ranges near float64's limit. (The outlier escape decision used to flip too:
    fixed by its exact shortcut, §5.1.1.)
- **Edits are stable.** Changing a sample leaves every other sample's q unchanged unless the step
  changes.
  - The step changes only when the range crosses a power of two: the grid is absolute, so a new
    minimum doesn't move it.
  - Why absolute: with a grid scaled to the range, a new maximum re-rounds every sample (95% of
    untouched samples changed in testing).
- **`update` leaves other blocks untouched.** It replaces or appends whole blocks of a block group,
  of any size.
  - The other blocks' flags, grid exponent, grid scale, anchor, residuals, sample codes and time fields carry over
    unchanged: they are neither dequantized nor re-encoded, and decode to identical values.
  - Indices skipped past the block group's end are appended as empty blocks.
  - With a time axis, `update` takes the new blocks' times (required exactly when the block group
    has one). The updated series must be non-decreasing throughout, which it checks where a new
    block meets its non-empty neighbours.
  - Today every block is encoded independently, so without a target the updated block group
    matches encoding the updated series from scratch (with a time error, unless a new block was
    clamped to a stored neighbour, or a block before it changed, §4). The tests use that as an
    oracle; it isn't guaranteed (§6).
- **`upsert` is a single-pass Rust timestamp-keyed upsert plus range deletion, touching only the
  blocks it affects.**
  - **What it keeps:**
    - it first discards every sample timed in the optional `delete_ranges` (`[start, end)` each);
    - it then adds the new samples, which may be timed anywhere (a new sample inside a range is
      kept);
    - every existing sample with the same timestamp as a new one is discarded too: the new sample
      replaces it;
    - new samples sharing a timestamp are all kept, in their order;
    - optional `start_time`/`end_time` enforce row boundaries (`start_time <= t < end_time`);
    - with no ranges it is an upsert; with no samples, a deletion.
  - **Which blocks it touches:**
    - any block that no range meets and no new sample falls in is carried over verbatim at the
      byte level without decoding or re-quantizing;
    - touched contiguous spans are decoded, merged with surviving/new samples, and re-blocked
      using `block_sizing` (default `TimeBlockSizing()`, or fixed `int` `block_len`), returning
      `UpdatedGroup` with summary statistics for the newly encoded blocks;
    - for shifted or jittered backfills, pass `delete_ranges=contiguous_ranges(times, ...)` to
      wipe the contiguous region(s) cleanly without interleaving old and new timestamps.
  - **Which decisions it keeps:** a re-encoded block holds its stored block's decisions: its grid
    (power-of-two step, or decimal or scaled lattice) and its kept samples' escapes (stored
    exactly, not rounded again); only new samples are tested as outliers, as a fresh encode tests
    them. That skips the noise estimate, escape search and grid detection, whose thresholds would
    otherwise move kept samples whenever the merged block lands near one (each time within the
    bounds below, but avoidably). It holds while:
    - all of the block's kept samples come from one stored block and are at least half of it,
      and the block hasn't grown across a power of two: ⌊log₂ n⌋ ≤ ⌊log₂ n_stored⌋. Counts survive
      decoding exactly, so these rules add no threshold of their own, and every held decision
      rests on at least half its block's samples: a block grown from 100 to 10,000 samples by
      upserts is re-decided at 128, 256, …, 8,192; after a deletion, as soon as new samples
      outnumber the kept ones;
    - the decision is still admissible for the merged block: escapes within n/16; the bulk's index
      span within the `max_quantize_bits` budget; a power-of-two step no coarser than the
      guarantee allows (`min_quantize_bits`' bound when a noise floor could apply, else
      `max_quantize_bits`', or the `absolute_tolerance`); every new sample within a quarter of the
      finer of a decimal or scaled lattice's step and the `max_quantize_bits` step (or half a
      scaled lattice's step when that is inside the tolerance);
    - there is no `target_bits_per_sample` (the group's target re-coarsens blocks anyway).

    Otherwise, as for blocks of only new samples, it is decided afresh. Holding stays within the
    guarantees but can differ from a fresh encode either way until the next re-decision: new
    samples noisier than the old keep the old, finer step (more bytes, never more than at
    `max_quantize_bits`); new samples cleaner than the old keep a step the noise floor coarsened
    (more error than a fresh encode's on them, within `min_quantize_bits`' bound), even if the
    block's times no longer meet the floor's cadence rule. Re-encodes through the public decode
    and encode don't hold anything (the exceptions above).
  - **Error of kept samples:**
    - they are already points of the absolute grid (§5.5), so on the same or a finer step they
      come back bit for bit, however the merged block's min and max moved;
    - only a coarser step rounds them again, without bias (ties to even);
    - up to a total factor of 4 (one coarsening, or two halvings), the result is what rounding
      the first decode once onto the final grid would give (after a halving an odd index is a tie
      and goes to its even neighbour, so a second halving divides exactly);
    - past that the roundings compound: successive halvings move a sample at most ⅔ of the final
      step from its first decode (about 15% more RMS than rounding once), and any other mix of
      coarsenings (×2 then ×4, ×4 then ×4, ...) under one final step (0.71 the worst found);
      so its error stays under one step of the coarsest grid the block has used;
    - decimal data on a decimal grid stays exact;
    - on a scaled grid they are exact on any grid sharing its fine grid B^p / D (new samples from
      the same sensor: any N), and the index gcd's grids lie inside their base grid; leaving the
      fine grid rounds them once (half a power-of-two step), after which the bounds above hold.
      Tested with updates mixing same-grid, other-grid and noisy samples (`tests/test_scaled.py`).
  - **New times are stored exactly:** `upsert` rejects `params.time_error > 0` when inserting
    samples and stores new times exactly. A stored time is never rounded again (its original is
    gone, so a second rounding couldn't know how far it had moved already).
- **Lossless container operations (`split_tagged`, `concat`) never decode or re-quantize.**
  - `split_tagged` decompresses a tagged group's zstd frame once, copies each requested series'
    encoded block columns verbatim into its own zstd frame (`keep_tag=True` keeps the 1-series
    tag), and decodes bit-identically to the source series.
  - `concat` splices one or more non-overlapping single-series (or untagged) groups with matching
    `time_unit` and tag into one zstd frame verbatim; overlapping or decreasing timestamps across
    group boundaries are rejected (`ValueError`)—note that `time_error > 0` rounding near a
    boundary can occasionally push a group's last tick past the next group's first tick, in which
    case `upsert` should be used instead.
- **Times** decode exactly at `time_error` 0. With e > 0 (§4):
  - in each rounded block, none moves more than 1.02·e times the block's mean interval, and at
    most 5% more than e times their own interval (in an `update`, a block clamped to a stored
    neighbour moves by up to that neighbour's allowance);
  - the series stays non-decreasing;
  - a time is rounded once: `upsert` stores new times exactly.
- **Not guaranteed: that an update matches a fresh encode.** Today every block is encoded from its
  samples alone, so an updated block group matches encoding the updated series from scratch, and
  the tests use that as a convenient oracle. It is a consequence of keeping the encoder simple,
  not part of the format or the API: an encoder may use state between blocks, or a block's
  previous version on update (its grid, its step), as long as the bounds above hold.

## 7. Conformance tests

Where a test compares an update with a fresh encode, or a block in a group with the same block
alone, it uses today's encoder as an oracle: that is not a guarantee (§6).

1. **Round trip:** decode(encode(x)) has
   - max error ≤ 2^(e−1) for every block (≤ f·σ/2 on noise-floor blocks);
   - max error ≤ range / (2^min_quantize_bits − ½) always (range / 65,535 at 16 bits);
   - the decoded minimum within half a step of the minimum.
2. **Decimal:** values generated as `K / 10^d` with a range under 2^B steps decode bit-identical.
   **Scaled grids** (`tests/test_scaled.py`): thirds, 0.05, °F from 0.1 °C, 10 V / 4096 and
   10 V / 4095 ADC counts, a calibration offset and gain, a 4–20 mA scaling, odd integers and
   100 + 300·k take a scaled grid and decode bit-identical (float-computed steps within a quarter
   power-of-two step); each block encodes as it would alone; the decoder rounds once (against exact
   rational arithmetic, down to e = −1022 and up to 970) and rejects invalid scales.
3. **Fixed point:** y = decode(encode(x)) satisfies decode(encode(y)) = y, and encode(y) is
   byte-identical from the second encode on (§6).
4. **Edge cases:**
   - a constant block: all q = 0, decodes to lo exactly, including non-integers and extreme
     magnitudes;
   - a range just below a power of two (the exponent bump);
   - a minimum exactly halfway between grid points (q = 0, not −1);
   - [1, 2] at B = 12 (4,096 steps, grid-aligned data exact) and B = 16 (32,768 steps);
   - the storage edge at B = 16: a snap that would need q = 65,536 goes one level coarser;
   - a block whose range exceeds 2^B decimal steps falls back to the power-of-two grid;
   - fewer than 60 blocks; a short last block; block groups of different block counts and block
     sizes;
   - blocks of every size from 0 to 9 and over 1000 in one block group; block groups with no blocks
     or only empty ones;
   - blocks of up to 8 samples at the finest step and order 0, whatever the parameters, on a
     decimal grid (bit-exact) when one fits and decimal detection is on.
5. **Update:**
   - untouched blocks decode identically and keep their rows;
   - without a target, `update` (replacing blocks with ones of other sizes, emptying, and
     appending past a gap) is byte-identical to encoding the updated blocks;
   - `upsert` matches encoding the expected series (old samples outside the ranges and not sharing
     a time with a new one, plus the new ones) for: ranges filling gaps, covering whole blocks and
     straddling block edges; upserts with no ranges (including duplicate times in the new data and
     in the block group); and appending;
   - it decodes only the blocks it merges;
   - it accepts ranges as one pair, a list, a `(k, 2)` array of datetime64 or ticks, and naive
     datetimes.
6. **Non-finite:** NaN / ±inf runs at a block's start, middle and end, scattered, alternating,
   and whole blocks, on every signal kind and with the target:
   - exact NaN positions and infinities;
   - finite samples within the bounds;
   - summary statistics over the finite samples;
   - blocks without non-finite values byte-identical to block groups without the field;
   - `update` keeps existing codes.
7. **Limits:**
   - min/max_quantize_bits are never violated, with or without the noise floor and target;
   - the noise gate fires on white noise at 1e±300 and across ±DBL_MAX as at 1;
   - ranges from a few subnormals to past 2^1023 round-trip within the bounds, with no inf, and
     exponents, anchors and q matching exact rational arithmetic.
8. **Noise gate:**
   - it fires on white Gaussian noise, with or without a signal under it (a tone, a resonance,
     colored noise), and on a random walk (its top band is white: σ_e/2);
   - it never fires on a clean sine at any frequency, a chirp, a ramp or a square wave (with or
     without noise, its step stays within 0.16σ of that noise);
   - it fires on band-limited noise (an anti-alias filter cut at 0.25–0.48 of the sample rate) at
     no more than the passband's level;
   - it may fire on the float rounding noise of a smooth polynomial (the quadratic), with no
     effect, since that σ is far below the B-bit step;
   - on all clean test signals the block group is byte-identical with the noise floor on
     (f = 0.01–1) and off.
9. **Time axis:**
   - datetime64 in s, ms, µs and ns, and integer ticks with a time unit, round-trip exactly and in
     their unit; block groups without times decode `times = None`;
   - regular series store no planes; a gap makes only its block irregular, with the GCD as its
     step;
   - jitter takes the rounded mean as its reference, and skewed deltas the minimum;
   - only a block whose residuals reach 2^32 is wide-time;
   - these round-trip: equal timestamps, all-equal blocks, short last blocks, blocks of 0, 1 and
     2 samples (a 2-sample block whose delta exceeds int64 maximum), leading empty blocks before
     negative ticks, ticks at both ends of int64, and a block spanning more than half of it;
   - the encoder rejects decreasing times (within and across blocks), NaT, unsupported dtypes and
     units, and length mismatches;
   - `update` with times is byte-identical to encoding the edited series, and rejects missing,
     unexpected, mis-shaped, wrong-unit or out-of-order times.
10. **Snapped grid** (`tests/test_grid.py`):
    - the exponent rule picks at most one level finer than the unsnapped rule (only below 16
      bits) and one coarser (only at 16), and its grid fits L;
    - decoded values are fixed points block by block wherever the re-encode picks the same step:
      noisy, smooth, stepped, short and at extreme magnitudes;
    - re-encoding decoded values one level coarser keeps their mean (ties to even);
    - re-encoding with one bit fewer each time: up to a total factor of 4, exactly rounding the
      first decode once; within ⅔ of the final step while every step was a halving, and within
      one final step otherwise;
    - 200 straddling updates that move the block's min and max keep the kept samples' error under
      one step of the coarsest grid used, unchanged while the step is.
11. **Time error** (§4, `tests/test_time_error.py`):
    - every rounded block keeps to the check (none beyond 1.02·e mean intervals, at most 5% beyond
      e of their own interval), at several jitters, time errors and periods (1 ms, 16.667 ms),
      before 1970, and on random sequences of blocks of different clocks (regular, jittered,
      Poisson, bursts, 1024 Hz), which are never rejected and stay in order;
    - a clock with jitter of a fifth of e stores every block as regular; a regular grid's block
      group is byte-identical to the one at e = 0;
    - a decrease that rounding would hide, and NaT, are rejected, in one block group and between
      the block groups of `encode`;
    - at a rate change the block that moved more gives way, in `encode_blocks` and across the
      block groups of `encode`; an exact block next to a lattice block keeps its times; the order
      fix never moves a tick further than its rounding did;
    - a burst after a regular block isn't put on its lattice, and a slow block after a fast
      regular one still rounds;
    - re-sending either block of a rate change with `update` gives the same block group; an
      overlap beyond the clamp is rejected;
    - `upsert` stores new times exactly and rejects new samples with `time_error > 0`;
    - clocks no 1-2-5 step divides (exact and jittered 1024 Hz, jittered 60 and 30 Hz) store every
      block as regular on its own lattice;
    - free-running clocks (at a candidate phase, between two, and drifting) round onto their own
      phase, every block at one phase; a regular block off every grid keeps its times; `update`
      keeps a stored block's phase (re-sending gives the block group back).
12. **Fuzz** (`tests/test_fuzz.py`), every case checked with `signewton.codec.verify` (below). Each case
    reproduces from its (seed, case); found cases are pinned.
    - **Values:** random block groups of 1 to 2,500 samples (up to three blocks of 1,000) across the
      double range (noise, scaled, decimal and power-of-two grids, near misses, constants,
      subnormals, 20% with non-finite values) under six params, through `encode_group`: no crash,
      every check of `verify.encode_group`, and without a target the fixed point in values and
      bytes and each block encoded as it would be alone. `python tests/test_fuzz.py --seeds 0-39`
      runs 60,000 cases (none fail).
    - **Timed:** the same values on random clocks (regular, jittered, with gaps, events, duplicate
      times) in every time unit, with a time error of 0 to 0.5, through `encode_group` or
      `encode_blocks`, then one to three updates (`update` or `upsert` with upserts and range
      deletions), each checked against its input.
      `python tests/test_fuzz.py --fuzzer timed --seeds 0-39 --cases 500` runs 20,000 cases.
    - **Decimal:** decimals of −3 to 8 places (noise, walks, a few levels; 1 to ~300,000 steps
      wide) under five params (noise floor off and on, decimal grids only, 10 and 4 bits), through
      `encode_group` then `update`, or `encode_blocks` then `upsert`, checked with
      `decimals`. It found a block spanning one decimal step that missed its grid at 4 bits
      (§5.3, the coarsest candidate), pinned. `--fuzzer decimal --seeds 0-19 --cases 300` runs
      6,000 cases.

**Checking production output.** `signewton.codec.verify` checks a call's result against its arguments:
`verify.encode_group(result, x, params, block_len=1000, times=t)` returns the guarantees of §6 the result broke
(an empty list if none), for every encode and update function, and `verify.fixed_point(group)`
re-encodes the decoded data. It decodes the result and uses no encoder code, so an encoder bug
can't hide itself; the encode path is unchanged. A check costs about as much as the encode,
so check a sample of block groups. With `decimals=p` it also checks that blocks of p-place
decimals decode bit for bit where the guarantee above holds (no target, the noise floor off or
fewer than 128 samples, fewer than 2^(B−1) steps). Not checked: the noise floor's f·σ/2, decimal
exactness without `decimals` (which data are decimals is the caller's knowledge), and bounds over
several updates.

## References

- Quantization: https://en.wikipedia.org/wiki/Quantization_(signal_processing)
- Noise estimate (§5.2): [mean absolute deviation](https://en.wikipedia.org/wiki/Average_absolute_deviation)
  and [autocorrelation](https://en.wikipedia.org/wiki/Autocorrelation).
- Decimal detection (§5.3) is related to ALP: A. Afroozeh, L. Kuffó, P. Boncz,
  [SIGMOD 2024](https://doi.org/10.1145/3626717).
