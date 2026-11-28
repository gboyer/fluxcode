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
- **Layout heuristic (efforts 1–2):** unchanged `BYTE_PLANES_MAX_SHARE = 0.01`.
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
`plant-mix-exc-1d` by 6.3% and separate `hydraulic-10cyc` by 3.9% compared to the earlier unflushed
baseline.)*

## 2. Efforts 1, 2, 4 (tagged `shape` vs separate at same effort)

| scenario | e1 size | e2 size | e4 size | e1 enc (sep / tag) | e4 enc (sep / tag) |
|---|---:|---:|---:|---:|---:|
| plant-mix-1h | −5.3% | −5.2% | −5.0% | 7.98 / 8.06 ms | 10.86 / 10.26 ms |
| plant-mix-1h-10m | −6.4% | −6.3% | −6.0% | 8.43 / 8.89 ms | 11.35 / 10.81 ms |
| plant-mix-exc-1d | +1.3% | +1.3% | −1.2% | 29.45 / 36.18 ms | 49.42 / 60.93 ms |
| sparse-1d | −71.6% | −71.5% | −71.0% | 8.15 / 4.27 ms | 9.38 / 4.38 ms |
| hydraulic-10cyc | +2.6% | +1.3% | +4.1% | 4.46 / 5.14 ms | 5.33 / 5.86 ms |
| plant+waveforms | −0.6% | −0.6% | −0.5% | 31.90 / 35.71 ms | 43.10 / 46.15 ms |
| real-mixed | +0.5% | +0.4% | +1.0% | 30.67 / 35.06 ms | 40.68 / 46.07 ms |
| appliances-8 | +9.6% | +10.1% | −0.9% | 1.34 / 1.46 ms | 1.76 / 1.90 ms |

- At efforts 1–2 (non-default), the 1% wide-residual heuristic can pick bit planes on a mostly
  smooth group containing a single noise channel (`appliances-8` +9.6% / +10.1%; see Open issues in
  `docs/design/multi-series.md`). Default effort 4 tries both layouts and hits **−0.9%**.
- On `plant-mix-exc-1d` (244 tags, 3.43M samples), removing the group-sized intermediate column
  copy cut the tagged-vs-separate encode gap from ~45% to ~23% (60.9 vs 49.4 ms at effort 4;
  36.2 vs 29.5 ms at effort 1).

## 3. Decode speed (effort 4, Rust, ms)

| scenario | separate | tagged | + `.series()` (lazy) | + 1 tag lookup | + all tags `dict()` |
|---|---:|---:|---:|---:|---:|
| plant-mix-1h | 2.31 | 1.42 | 1.44 | 1.38 | 1.67 |
| plant-mix-1h-10m | 2.33 | 1.47 | 1.46 | 1.47 | 1.73 |
| plant-mix-exc-1d | 17.44 | 15.07 | 14.94 | 14.99 | 15.25 |
| sparse-1d | 1.48 | 0.24 | **0.24** | **0.28** | 1.15 |
| hydraulic-10cyc | 0.75 | 0.60 | 0.60 | 0.61 | 0.62 |
| plant+waveforms | 9.64 | 9.15 | 9.13 | 9.17 | 9.44 |
| real-mixed | 8.66 | 9.06 | 9.06 | 9.01 | 9.10 |
| appliances-8 | 0.32 | 0.27 | 0.27 | 0.28 | 0.28 |

- Lazy `DecodedGroup.series()` eliminates the 1.2 ms eager-allocation penalty on 1,000 sparse
  tags: `decode_group(g).series()` takes **0.24 ms** (6.2× faster than separate), and reading a
  single tag takes **0.28 ms** (5.3× faster than separate).
