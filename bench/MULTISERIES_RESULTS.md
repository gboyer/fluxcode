# Tagged multi-series block groups: production results (2026-12-02)

Branch `per-series-layout`. Rust codec (`fluxcode_rs` release build), AC power (`pmset -g batt`
confirmed `AC Power`). Sizes are deterministic; timings are time-budgeted min (≥ 5 reps,
≥ 50 ms per measurement) with input dicts pre-built outside the timed loop. Script:
`bench/multiseries.py`; raw numbers: `bench/MULTISERIES_results.json`.

## Production policy

- **Wire format:** header flag bit 5 (`0x20`) = tagged group; 10-byte header with `num_series`
  (`uint16`, `1..=65,535`, header bit 0 MUST be `0`); body opens with byte-planed
  `series_block_counts` (`uint16`), `series_layouts` (`ceil(num_series / 8)`-byte LSB-first bitmask
  selecting byte vs. bit planes per series), and NUL-terminated unique UTF-8 tags (`1..=255` bytes).
  `time_starts` restarts at each series' first block. Untagged groups are byte-for-byte unchanged.
- **Series order:** `"shape"` (default: O(n) 17-bin residual bit-width histogram `(p95, mean, tag)`),
  `"tag"`, or `"input"`.
- **Flush & layout policy by effort (multi-series tagged groups):**
  - Always flush a zstd block after the series table.
  - **Efforts 1–2:** per-series 1% wide-residual heuristic + density flushes (`FLUSH_MIN_PLANE_BYTES
    = 1024`, `SERIES_FLUSH_MIN_BYTES = 16384`), zstd level 1 / 3.
  - **Efforts 3–4 (default):** uniform best of byte vs. bit planes + density flushes, zstd level 3.
  - **Efforts 5–8:** per-series zstd level-1 trial (`TRIAL_MIN_PLANE_BYTES = 64` fallback to 1%
    rule, all-zero shortcut) + gated order-0 entropy flushes (`ENTROPY_FLUSH_PENALTY_BYTES = 64`,
    planes ≥ 1 KiB), zstd level 3.
  - **Effort 9:** best of the per-series entropy-flushed layout and both uniform density-flushed
    layouts at zstd levels 3 & 9 (never larger than efforts 3–8).
- **Zero-copy body assembly:** `write_body_from_series` writes directly from per-series encoded
  columns into the flat body buffer without an intermediate group-sized concatenation copy.
- **Lazy `DecodedGroup.series()`:** returns a `Mapping[str, DecodedGroup]` view that slices
  parent arrays on demand.

## 1. Size: one tagged group vs one group per series (effort 4)

`separate` = sum of flushed untagged groups (effort 4) + raw tags (`len + 1`). Columns: tagged
group by series order.

| scenario | series | samples | separate | input | tag | shape (default) |
|---|---:|---:|---:|---:|---:|---:|
| plant-mix-1h | 300 | 1.08M | 588,782 | −3.7% | −4.1% | **−5.0%** |
| plant-mix-1h-10m | 300 | 1.08M | 599,581 | −4.9% | −5.1% | **−6.0%** |
| plant-mix-exc-1d | 244 | 3.43M | 4,783,762 | +0.1% | −0.4% | **−1.2%** |
| sparse-1d | 1000 | 10k | 105,163 | −67.8% | −70.6% | **−71.0%** |
| hydraulic-10cyc | 17 | 437k | 240,292 | +4.0% | +4.6% | **+4.1%** |
| plant+waveforms | 307 | 3.36M | 3,395,942 | −0.3% | −0.3% | **−0.5%** |
| real-mixed | 39 | 2.93M | 3,163,874 | +1.0% | +1.2% | **+1.0%** |
| appliances-8 | 8 | 152k | 68,655 | −1.1% | −1.1% | **−0.9%** |

## 2. Efforts 1, 2, 4, 5, 9 (tagged `shape` vs separate at same effort)

| scenario | e1 size | e2 size | e4 size | e5 size | e9 size | e4 enc (sep / tag) | e5 enc (tag) | e9 enc (tag) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| plant-mix-1h | −5.3% | −5.2% | −5.0% | −4.9% | −4.9% | 11.27 / 10.90 ms | 13.36 ms | 31.61 ms |
| plant-mix-1h-10m | −6.4% | −6.3% | −6.0% | −6.2% | −5.9% | 11.57 / 10.88 ms | 13.55 ms | 32.31 ms |
| plant-mix-exc-1d | −2.6% | −2.3% | −1.2% | −2.1% | −2.1% | 60.96 / 72.98 ms | 72.75 ms | 256.65 ms |
| sparse-1d | −71.1% | −71.2% | −71.0% | −70.9% | −71.8% | 10.02 / 4.60 ms | 4.59 ms | 6.36 ms |
| hydraulic-10cyc | +0.1% | −0.1% | +4.1% | **−0.4%** | **−0.4%** | 6.03 / 6.56 ms | 7.25 ms | 14.71 ms |
| plant+waveforms | −0.9% | −0.9% | −0.5% | −0.9% | −0.9% | 59.63 / 62.48 ms | 68.35 ms | 160.58 ms |
| real-mixed | +0.2% | +0.1% | +1.0% | **−0.1%** | **−0.1%** | 57.78 / 62.96 ms | 66.52 ms | 156.13 ms |
| appliances-8 | **−2.3%** | **−1.2%** | −0.9% | −1.0% | +0.3% | 1.76 / 1.89 ms | 2.27 ms | 7.13 ms |

- At efforts 1–2, applying the 1% wide-residual rule per series fixes the old mixed-channel penalty
  (`appliances-8` +9.6% / +10.1% → **−2.3% / −1.2%**; `hydraulic-10cyc` +2.6% / +1.3% → **+0.1% /
  −0.1%**; `plant-mix-exc-1d` +1.3% → **−2.6% / −2.3%**).
- At efforts 5–8, the per-series level-1 trial + gated order-0 entropy flush shrinks heterogeneous
  sets (`hydraulic-10cyc` +4.1% → **−0.4%**, `real-mixed` +1.0% → **−0.1%**, `plant-mix-exc-1d`
  −1.2% → **−2.1%**) with `TRIAL_MIN_PLANE_BYTES = 64` keeping `sparse-1d` at zero added encode time
  (4.59 vs. 4.60 ms).
- At effort 9, trying both per-series and uniform layouts guarantees no block group is ever larger
  than effort 4 or effort 5.

## 3. Decode speed (effort 4, Rust, ms)

| scenario | separate | tagged | + `.series()` (lazy) | + 1 tag lookup | + all tags `dict()` |
|---|---:|---:|---:|---:|---:|
| plant-mix-1h | 2.30 | 1.34 | 1.34 | 1.35 | 1.59 |
| plant-mix-1h-10m | 2.39 | 1.38 | 1.39 | 1.40 | 1.64 |
| plant-mix-exc-1d | 16.86 | 14.77 | 14.55 | 14.51 | 14.74 |
| sparse-1d | 1.51 | 0.22 | **0.22** | **0.26** | 1.13 |
| hydraulic-10cyc | 0.70 | 0.59 | 0.59 | 0.59 | 0.60 |
| plant+waveforms | 9.35 | 9.02 | 9.03 | 8.97 | 9.31 |
| real-mixed | 8.36 | 8.77 | 8.81 | 8.73 | 8.76 |
| appliances-8 | 0.30 | 0.26 | 0.26 | 0.26 | 0.27 |

- Lazy `DecodedGroup.series()` eliminates the eager-allocation penalty on 1,000 sparse
  tags: `decode_group(g).series()` takes **0.22 ms** (6.79× faster than separate), and reading a
  single tag takes **0.26 ms** (5.87× faster than separate).
