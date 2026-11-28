# Tagged multi-series block groups: production results (2026-11-28)

Branch `multi-series-prod`. Rust codec (`fluxcode_rs` release build), AC power (`pmset -g batt`
confirmed `AC Power`). Sizes are deterministic; timings are best of 3–7. Script:
`bench/multiseries.py`; raw numbers: `bench/MULTISERIES_results.json`.

## Production policy

- **Wire format:** header flag bit 5 (`0x20`) = tagged group; 10-byte header with `num_series`
  (`uint16`, `1..=65,535`); body opens with byte-planed `series_block_counts` (`uint16`) and
  NUL-terminated unique UTF-8 tags (`1..=255` bytes). `time_starts` restarts at each series'
  first block. Untagged groups are byte-for-byte unchanged.
- **Series order:** `"shape"` (default: O(n) 17-bin residual bit-width histogram `(p95, mean, tag)`),
  `"tag"`, or `"input"`.
- **Three-part flush policy (fixed constants, enabled at every effort level 1–9):**
  1. Always flush a zstd block after the series table in tagged groups.
  2. `FLUSH_MIN_PLANE_BYTES = 1024`: flush after metadata and each dense residual plane when a
     plane is at least 1 KiB.
  3. `SERIES_FLUSH_MIN_BYTES = 16384`: flush at series boundaries inside each residual plane
     when both sides are at least 16 KiB.
- **Multi-series layout heuristic:** `TAGGED_BYTE_PLANES_MAX_SHARE = 0.35` when `num_series > 1`
  (vs `BYTE_PLANES_MAX_SHARE = 0.01` for single-series groups).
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

*(Note: `separate` here also benefits from the new effort-4 plane flushes, which shrank separate
`plant-mix-exc-1d` by 6.3% and separate `hydraulic-10cyc` by 3.9% compared to the prototype's
unflushed baseline.)*

## 2. Efforts 1, 2, 4 (tagged `shape` vs separate at same effort)

| scenario | e1 size | e2 size | e4 size | e1 enc (sep / tag) | e4 enc (sep / tag) |
|---|---:|---:|---:|---:|---:|
| plant-mix-1h | −5.3% | −5.2% | −5.0% | 7.57 / 7.88 ms | 10.29 / 9.67 ms |
| plant-mix-1h-10m | −6.4% | −6.3% | −6.0% | 8.00 / 8.44 ms | 10.89 / 10.34 ms |
| plant-mix-exc-1d | −4.4% | −3.9% | −1.2% | 29.05 / 36.35 ms | 48.96 / 60.77 ms |
| sparse-1d | −71.0% | −71.1% | −71.0% | 8.23 / 4.27 ms | 9.47 / 4.39 ms |
| hydraulic-10cyc | −1.0% | −0.9% | +4.1% | 4.48 / 4.98 ms | 5.34 / 5.82 ms |
| plant+waveforms | −0.6% | −0.6% | −0.5% | 31.91 / 35.80 ms | 42.27 / 45.56 ms |
| real-mixed | +0.5% | +0.4% | +1.0% | 30.55 / 34.85 ms | 38.99 / 46.15 ms |
| appliances-8 | −4.9% | −4.3% | −0.9% | 1.26 / 1.37 ms | 1.77 / 1.79 ms |

- With `TAGGED_BYTE_PLANES_MAX_SHARE = 0.35`, effort 1 and effort 2 no longer mispredict bit
  planes on `appliances-8` (previously +9.6% to +14% larger, now **−4.9%** / **−4.3%**) or
  `plant-mix-exc-1d` (previously +1.3%, now **−4.4%** / **−3.9%**).
- On `plant-mix-exc-1d` (244 tags, 3.43M samples), removing the group-sized intermediate column
  copy and predicting byte planes first cut the tagged-vs-separate encode gap from **+45%**
  (prototype: 56.4 vs 38.8 ms) to **+24%** (60.8 vs 49.0 ms at effort 4; 36.3 vs 29.1 ms at
  effort 1).

## 3. Decode speed (effort 4, Rust, ms)

| scenario | separate | tagged | + `.series()` (lazy) | + 1 tag lookup | + all tags `dict()` |
|---|---:|---:|---:|---:|---:|
| plant-mix-1h | 2.18 | 1.31 | 1.30 | 1.32 | 1.55 |
| plant-mix-1h-10m | 2.40 | 1.40 | 1.38 | 1.39 | 1.62 |
| plant-mix-exc-1d | 16.71 | 15.28 | 14.90 | 15.05 | 15.30 |
| sparse-1d | 1.47 | 0.24 | **0.24** | **0.28** | 1.15 |
| hydraulic-10cyc | 0.70 | 0.58 | 0.61 | 0.58 | 0.63 |
| plant+waveforms | 9.47 | 9.07 | 9.04 | 9.13 | 9.36 |
| real-mixed | 8.56 | 8.98 | 9.02 | 9.03 | 8.94 |
| appliances-8 | 0.32 | 0.27 | 0.27 | 0.27 | 0.28 |

- Lazy `DecodedGroup.series()` eliminates the 1.2 ms eager-allocation penalty on 1,000 sparse
  tags: `decode_group(g).series()` takes **0.24 ms** (6.1× faster than separate), and reading a
  single tag takes **0.28 ms** (5.3× faster than separate).
