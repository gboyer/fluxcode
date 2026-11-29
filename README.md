# fluxcode

Bounded-error compression for float64 time series, built for scientific and engineering data.

Fluxcode compresses float64 streams into self-describing block groups with a hard per-sample error bound, while automatically detecting and preserving values on exact binary, decimal, or rational-step grids (such as `0.01`, `0.05`, thirds, or calibrated ADC counts) whenever the bit range allows.

**Live benchmarks & documentation:** [gboyer.github.io/fluxcode/report/](https://gboyer.github.io/fluxcode/report/) — covering value compression ([Benchmarks](https://gboyer.github.io/fluxcode/report/public.html)), time compression ([Timestamps](https://gboyer.github.io/fluxcode/report/time.html)), multi-series packing ([Multi-Series](https://gboyer.github.io/fluxcode/report/series.html)), cardinality reduction ([Fluxprune](https://gboyer.github.io/fluxcode/report/prune.html)), the [Format Specification](https://gboyer.github.io/fluxcode/report/spec.html), and [Experiments & Case Studies](https://gboyer.github.io/fluxcode/report/experiments.html) (synthetic edge cases, swinging-door historian, and rate control).

## Key properties

- **Fast**: On a single Apple M3 core, fluxcode decodes at ~6.4 GB/s and encodes at ~1.4 GB/s at default effort (~2.1 GB/s at `effort=1`), scaling to ~27 GB/s decode across 8 threads. The codec is written in Rust (`fluxcode-core` + PyO3 `fluxcode-rs`) and releases the GIL across threads.
- **Self-describing block groups & multi-series packing**: Each block holds 0 to 65,535 samples (fixed-size blocks, explicit sizes, or fixed time durations for late/gapped arrivals). Blocks are grouped into a single zstd frame with bit- or byte-shuffled residuals; decoding needs only the payload bytes. Multiple tagged series can also be packed into one group (`encode_tagged` / `DecodedGroup.series()`) while keeping every series bit-identical to standalone encoding.
- **Per-block quantization & exact grids**: Each block quantizes to up to 2¹⁶ steps across its range. Blocks on exact decimal grids (`10^p`) or rational-step grids (`N / D` times a power of 10 or 2, `N, D ≤ 65,535`, with an offset — e.g. `0.05`, `0.18`, thirds, `10 V / 4095`) are detected automatically and round-trip bit for bit.
- **Multi-order delta prediction**: Picks raw samples or 1st, 2nd, or 3rd differences per block by residual variance.
- **Full IEEE 754 float64 range**: Round-trips `NaN` (canonical quiet NaN), `±inf`, subnormals, and extreme magnitudes; isolated outliers/error codes are escaped so they do not coarsen neighboring samples.
- **Optional timestamps**: Stores exact `s`, `ms`, `us`, or `ns` timestamps (~65 bytes per regular block group), or lossy timestamps within a configurable fraction of the sample interval (`time_error`) to collapse clock jitter back onto a regular grid.

### Encoding controls

- **Noise floor** (`noise_floor_sigma=0.25`, `0` to disable): Estimates each block's high-frequency noise σ and avoids keeping detail finer than `f · σ` (bounding error at `f · σ / 2`, ~23 dB below the noise spectrum), while leaving clean periodic signals, short blocks (< 128 samples), and irregular sparse archives untouched.
- **Absolute tolerance** (`absolute_tolerance=0.0`): Optional per-series absolute error allowance in the data's own units (e.g. sensor accuracy), letting quiet blocks coarsen up to `2 × absolute_tolerance`.
- **Time error** (`time_error=0.0`, up to `0.5`): Rounds jittered timestamps to a 1-2-5 step or fitted clock lattice at the clock's own phase so 95% of timestamps move by at most `time_error` of their own interval. Update groups with `time_error` via `replace_time_blocks` from source data.
- **Target bit rate** (`target_bits_per_sample=None`, `≥ 6.0` when set): Soft per-group size cap guided by an entropy estimator.
- **Effort** (`effort=4`, range `1–9`): Trades encode time for size without changing decoded values — choosing bit vs. byte planes, per-plane zstd blocks (at every effort for planes ≥ 1 KiB), and zstd level 9 (at effort 9).

**Status:** `0.1.0` (alpha). The wire format is version 1 ([docs/SPEC.md](docs/SPEC.md)); decoders reject unknown versions. Both API and format may change before 1.0.

## Install

```sh
pip install git+https://github.com/gboyer/fluxcode
# or
uv add git+https://github.com/gboyer/fluxcode
```

Requires Python 3.10+ (`numpy`, `zstandard`, and `fluxcode-rs`, built in Rust from [rust/](rust/)).

## Quickstart

```python
import numpy as np
import fluxcode

rng = np.random.default_rng(0)
t = np.arange(30_000) / 1000  # 30 s at 1 kHz: 30 blocks of 1000
x = 100 * np.sin(2 * np.pi * 3.3 * t) + rng.normal(0, 1, t.size)

# One block group = one storage row, self-describing on decode.
encoded = fluxcode.encode_group(x, block_len=1000)
decoded = fluxcode.decode_group(
    encoded.payload
)  # DecodedGroup(values, times, block_sizes)
print(
    f"{8 * len(encoded.payload) / x.size:.2f} bits/sample, "
    f"max error {np.abs(decoded.values - x).max():.3f}"
)

# Decimal / rational-step data (here prices rounded to cents) decodes bit for bit.
price = np.round(20 + np.cumsum(rng.normal(0, 0.05, 5_000)), 2)
assert np.array_equal(
    fluxcode.decode_group(fluxcode.encode_group(price, block_len=1000).payload).values,
    price,
)

# Timestamps (datetime64 in s/ms/us/ns, or integer ticks with time_unit) are exact by default.
stamps = np.datetime64("2026-09-27T00:00", "ns") + np.arange(x.size) * np.timedelta64(
    1, "ms"
)
stamps[12_345:] += np.timedelta64(2, "s")  # a gap: only its block pays for it
timed = fluxcode.encode_group(x, block_len=1000, times=stamps)
assert np.array_equal(fluxcode.decode_group(timed.payload).times, stamps)
assert timed.block_start_times.shape == timed.block_min.shape

# Replace block 3 and append block 30 without re-encoding untouched blocks.
new_blocks = 100 * np.sin(
    2 * np.pi * 3.3 * (np.arange(2000).reshape(2, 1000) / 1000 + 30)
)
updated = fluxcode.update(encoded.payload, {3: new_blocks[0], 30: new_blocks[1][:700]})
assert fluxcode.decode_group(updated.payload).values.size == 30_700

# Fixed-duration time blocks (1 s each) with upserts and range deletion.
ms = np.datetime64("2026-09-27T00:00", "ms") + np.arange(x.size)
hour = {"start_time": ms[0], "block_duration": np.timedelta64(1, "s")}
first, late = slice(0, 10_000), slice(10_000, 20_000)
enc_tb = fluxcode.encode_time_blocks(x[first], ms[first], **hour)
gap = (ms[10_000], ms[20_000])  # [start, end)
upd_tb = fluxcode.update_time_blocks(
    enc_tb.payload, x[late], ms[late], delete_ranges=gap, **hour
)
assert fluxcode.decode_group(upd_tb.payload).block_sizes.tolist() == [1000] * 20

# Multi-series tagged group: pack several timed series into one payload and read via lazy .series().
tagged = fluxcode.encode_tagged(
    {
        "TI-101": fluxcode.SeriesInput(price, ms[:5_000]),
        "PI-202": fluxcode.SeriesInput(x[:5_000], ms[:5_000], absolute_tolerance=0.2),
    },
)
assert np.array_equal(
    fluxcode.decode_group(tagged.payload).series()["TI-101"].values, price
)
# Demux losslessly into per-tag payloads (zero re-quantization):
per_tag = fluxcode.split_tagged(tagged.payload)

# Long series: encode() splits into block groups; decode() accepts EncodedSeries or payloads.
series = fluxcode.encode(np.tile(x, 5), block_len=1000, blocks_per_group=60)
assert sum(len(d.values) for d in fluxcode.decode(series)) == 5 * x.size
```

This prints `5.77 bits/sample, max error 0.125`: the σ = 1 noise triggers the noise floor, setting the step to 0.25σ.

## API overview

All encode functions return per-block summary statistics alongside the compressed payload; decoding does not need them. A block group holds up to 65,535 blocks and 2²⁶ (67,108,864) samples. All encode/update functions accept `effort=4` (`1–9`, container compression effort; never changes decoded values) and single-series encode/update functions accept `absolute_tolerance=0.0` (physical-unit error bound).

- `encode_group(samples, params=Params(), *, block_len, times=None, time_unit=None, tag=None, absolute_tolerance=0.0, effort=4) -> EncodedGroup`
  Encodes a 1D series into fixed-size blocks (`1..65,535`; final block may be short). Pass `tag=` to store a series tag in the group. Returns `EncodedGroup(payload, block_min, block_max, block_mean, block_start_times, tags, series_block_counts)`.
- `encode_blocks(samples, block_sizes, params=Params(), *, times=None, time_unit=None, tag=None, absolute_tolerance=0.0, effort=4) -> EncodedGroup`
  Encodes explicit block sizes (`0..65,535` each) from a flat sample array (like Arrow list arrays). Empty blocks get `NaN` stats and `NaT` start times; blocks of ≤ 8 samples skip analysis and use the finest step.
- `encode_tagged(series: Mapping[str, SeriesInput], params=Params(), *, block_sizing=TimeBlockSizing(), time_unit=None, effort=4, order="shape") -> EncodedGroup`
  Packs 1 to 65,535 tagged timed series into one block group (ordered by residual shape, tag, or input order), preserving bit-for-bit parity with encoding each series alone. Each `SeriesInput(values, times, block_sizes=None, absolute_tolerance=0.0)` can specify explicit block sizes and its own physical-unit tolerance; otherwise `block_sizing` (epoch-aligned `TimeBlockSizing` or fixed `int` `block_len`) divides it automatically.
- `encode_time_blocks(samples, times, params=Params(), *, start_time, block_duration, end_time=None, time_unit=None, tag=None, absolute_tolerance=0.0, effort=4) -> EncodedGroup`
  Partitions timed samples into fixed-duration buckets `[start_time + b·block_duration, start_time + (b+1)·block_duration)` with optional strict `end_time` guard. `start_time` and `block_duration` are not stored in the payload; keep them alongside the group (e.g. in its storage key).
- `encode(samples, params=Params(), *, block_len, blocks_per_group, times=None, time_unit=None, absolute_tolerance=0.0, effort=4) -> EncodedSeries`
  Splits a long series into multiple block groups, returning `EncodedSeries(groups)` with flattening properties `payloads`, `block_min`, `block_max`, `block_mean`, and `block_start_times`.
- `decode_group(payload) -> DecodedGroup` / `decode(groups) -> list[DecodedGroup]`
  Returns `DecodedGroup(values, times, block_sizes, tags, series_block_counts)`. `times` is a `datetime64` array in the encoded unit (`s`, `ms`, `us`, or `ns`), or `None` if untimed. For tagged groups, `decoded.series()` returns a lazy zero-copy `Mapping[str, DecodedGroup]` view by tag.
- `split_tagged(payload, tags=None, *, effort=4, keep_tag=True) -> dict[str, bytes]` / `concat(payloads, *, effort=4) -> bytes`
  Lossless container operations (zero decoding, zero re-quantization): demux a tagged group into per-tag payloads, or concatenate non-overlapping single-series payloads into one zstd frame.
- `upsert(payload, samples, times, params=Params(), *, delete_ranges=None, start_time=None, end_time=None, block_sizing=TimeBlockSizing(), time_unit=None, absolute_tolerance=0.0, effort=4) -> UpdatedGroup`
  Single-pass Rust timestamp-keyed upsert and range deletion for any timed single-series block group, carrying untouched blocks over verbatim without re-quantizing. Pair with `contiguous_ranges(times, *, max_gap=None, deadband=None)` to replace shifted/jittered backfill windows cleanly.
- `update(payload, blocks, params=Params(), *, times=None, time_unit=None, absolute_tolerance=0.0, effort=4) -> UpdatedGroup`
  Replaces or appends whole blocks by index (`{index: samples}`) without decoding untouched blocks. Returns `UpdatedGroup(payload, indices, block_min, block_max, block_mean, block_start_times)` for the re-encoded blocks.
- `update_time_blocks(payload, samples, times, params=Params(), *, start_time, block_duration, end_time=None, delete_ranges=None, time_unit=None, absolute_tolerance=0.0, effort=4) -> UpdatedGroup`
  Deletes samples in `delete_ranges` (`[start, end)` pairs) and upserts new samples (exact timestamps only; untouched blocks are carried over directly).
- `replace_time_blocks(payload, blocks, samples, times, params=Params(), *, start_time, block_duration, end_time=None, time_unit=None, absolute_tolerance=0.0, effort=4) -> UpdatedGroup`
  Re-encodes the specified block indices from source samples; use this to update time-block groups when `time_error > 0`.
- `time_block_sizes(times, sizing=TimeBlockSizing(), *, time_unit=None) -> np.ndarray` / `contiguous_ranges(times, *, max_gap=None, deadband=None, time_unit=None) -> np.ndarray`
  Epoch-aligned automatic time-block sizing (log-ratio distance to `preferred_size`, power-of-2 time subdivision on bursts) and contiguous region detection for shifted-timestamp backfills.
- `Params` (scale-free fidelity policy):
  `min_quantize_bits=6`, `max_quantize_bits=16`, `diff_orders=frozenset({0, 1, 2, 3})`, `noise_floor_sigma=0.25`, `target_bits_per_sample=None`, `grids="rational"` (`"binary" | "decimal" | "rational"`), `time_error=0.0` (`0–0.5`). See [docs/TUNING.md](docs/TUNING.md) for the rationale behind the defaults.

Timestamps must be naive (store UTC) and non-decreasing; duplicate timestamps are allowed. Pass `datetime64[s|ms|us|ns]` directly, or integer ticks with `time_unit`.

## Numbers

### Synthetic 1 GiB benchmark

1.00 GiB of synthetic 1 kHz float64 signals (15 signal types, 134,100 blocks) with default parameters, single-threaded on an Apple M3 (Python 3.11, NumPy 2.4). Error is the worst block's max error as a percentage of that block's range. Full tables (noise floor off, 6-bit target, efforts 1/5/9, thread scaling) are in [bench/RESULTS.md](bench/RESULTS.md); signal generators are in [tests/_signals.py](tests/_signals.py).

| signal | bits/sample | worst max error (% of range) | encode µs/block | decode µs/block |
|---|---:|---:|---:|---:|
| linear ramp | 0.02 | 0.0000% | 2.40 | 1.36 |
| square wave | 0.04 | 0.0000% | 2.96 | 1.57 |
| sine, 4.12 Hz | 2.40 | 0.0010% | 6.10 | 2.12 |
| sine, 50.3 Hz | 6.74 | 0.0010% | 6.06 | 2.16 |
| chirp | 7.81 | 0.0010% | 7.48 | 2.05 |
| random walk | 12.62 | 0.0015% | 5.63 | 1.82 |
| random walk rounded to 0.01 | 9.28 | 0% (exact) | 6.32 | 1.88 |
| sensor drift rounded to 0.1 | 1.78 | 0% (exact) | 6.23 | 2.19 |
| noisy sine (σ = 5) | 5.24 | 0.2334% | 4.26 | 1.58 |
| Gaussian spikes on uniform noise | 6.60 | 1.4661% | 5.06 | 1.86 |
| **all 15 signals (1.00 GiB)** | **4.76** | | **5.12** | **1.79** |
| random walk on thirds (not in the 15) | 3.97 | 0% (exact) | 10.82 | 2.36 |

Clean signals keep 16-bit range precision (≤ 0.0015% error); exact decimal and rational-step signals decode bit for bit; noisy blocks coarsen to 0.25σ (bounded by `min_quantize_bits` to < 1.6% of range). Efforts `3–8` now share the same plane-flushed default compression policy (with `effort=1` skipping the bit-vs-byte trial for faster encoding, and `effort=9` raising zstd to level 9; the table above is from the historical pre-flush snapshot in [bench/RESULTS.md](bench/RESULTS.md)). Byte planes gain more at lower `max_quantize_bits` (see [Codec Comparison](https://gboyer.github.io/fluxcode/report/codecs.html#scatter-kinds)). Across 4 threads on M3, throughput reaches ~5.6 GB/s encode and ~20.4 GB/s decode on `bench_gb.py` (~6.5 GB/s encode and ~27.1 GB/s decode on the 1,000-channel × 1-day stress run; see [docs/PERFORMANCE.md](docs/PERFORMANCE.md)).

### Real-world public datasets

Evaluated across **94 series** (**29.2M float64 samples**, 233.8 MB uncompressed) spanning **14 public dataset families** — CWRU bearing vibration, MIT-BIH ECG, IRIS seismic, BIDMC clinical monitors, UCI household power, hydraulics, SKAB industrial, air quality, appliances, NOAA buoys, ERA5 weather, Binance trades, smartphone IMU, and the Elf corpus. Across these families, default fluxcode averages **3.03–9.41 bits/sample** (6.8×–21.2× compression vs. float64), beating both raw zstd and byte-shuffled zstd on every family, with exact decimal/rational grid detection saving up to 57% over binary-only quantization (e.g. MIT-BIH ECG at 4.14 bits/sample, exact). See the [Public Datasets report](https://gboyer.github.io/fluxcode/report/public.html) and [experimental/public_datasets/RESULTS.md](experimental/public_datasets/RESULTS.md) for full per-series tables and timestamp-axis results.

## Guarantees

Stated formally in [docs/ENCODER.md §6](docs/ENCODER.md#6-guarantees):

- **Bounded error**: Every sample decodes within half its block's step, and never further than `range / (2^min_quantize_bits − ½)` (~1.6% at the default of 6), regardless of noise floor or rate target. Full-precision blocks stay within ~2⁻¹⁶ of range (0.0015%); noise-floor blocks within `f · σ / 2`.
- **Summary stats**: `block_min` and `block_max` are computed from the input samples; decoded values can sit up to half a step outside them.
- **No update drift**: Untouched blocks in `update` carry over byte-for-byte. Decoded values are grid points, so re-encoding on the same or finer step returns identical bytes, and repeated `update_time_blocks` merges stay within one step of the coarsest grid the block has used.
- **Exact decimal & rational grids**: Values on decimal steps `10^p` or rational steps (`k / 3`, `10 · c / 4095`) decode bit for bit when the block fits in the bit budget, has no `target_bits_per_sample`, and is not floored by white noise (`noise_floor_sigma=0` keeps noisy decimals exact too).
- **Outlier isolation**: Isolated glitches or error codes (e.g. `-9999`, `1e6`) are escaped separately so the rest of the block keeps its fine step.
- **Full float64 support**: `NaN` (as canonical quiet NaN), `±inf`, subnormals, and `±DBL_MAX` ranges all encode cleanly (`-0.0` decodes as `+0.0`).
- **Timestamps**: Exact by default. With `time_error=e`, timestamps stay ordered and inside their time blocks, none moves more than `e` times the block's mean interval (+2% margin), at most 5% move more than `e` times their own interval, and no timestamp is rounded twice.

To verify these invariants in production or tests, `fluxcode.verify` checks any call's result against its inputs and returns a list of violations (empty when all guarantees hold):

```python
violations = fluxcode.verify.encode_group(encoded, x, params, block_len=1000, times=t)
```

## How it works

Per block (details and pseudocode in [docs/ENCODER.md](docs/ENCODER.md)):

1. **Grid selection & quantization**: Picks a power-of-two step `2^e` (up to 2¹⁶ steps across the block's range), the coarsest exact decimal step `10^p`, or a scaled rational step `N / D · 10^p` (or `2^e`) found via approximate GCD of sample differences. Outliers are escaped separately.
2. **Noise floor**: Estimates top-band noise via clipped MAD of 12th differences with lag-1/lag-2 autocorrelation whiteness checks (plus lower-subband checks for band-limited DAQs and a first-difference cap). Skipped on blocks < 128 samples and on irregular/sparse timestamp cadences.
3. **Fixed polynomial predictors**: Selects difference order 0–3 per block by residual variance (as in Shorten and FLAC), wrapping residuals mod 2¹⁶.
4. **Zigzag & plane shuffle**: Zigzag-encodes signed residuals so small magnitudes have leading zero bits, then transposes across the block group into bit planes (or byte planes) so high planes become long zero runs.
5. **Zstandard framing**: Compresses the entire block group in one zstd frame (with per-plane zstd blocks for planes ≥ 1 KiB).

## Documentation

- [Live report & spec site](https://gboyer.github.io/fluxcode/report/): interactive benchmarks, public dataset results, and rendered spec.
- [docs/SPEC.md](docs/SPEC.md): wire format v1 layout, decoding rules, and conformance tests.
- [docs/ENCODER.md](docs/ENCODER.md): reference encoder algorithm, parameters, guarantees, and verification.
- [docs/PERFORMANCE.md](docs/PERFORMANCE.md): throughput, day-scale stress run, and Rust/SIMD notes.
- [docs/TUNING.md](docs/TUNING.md): measurements behind the parameter defaults and timestamp design.
- [bench/](bench/): benchmark scripts (`bench_gb.py`, `estimate.py`, `decimal_near_miss.py`, `multiseries.py`, `stress.py`, `time_axis.py`, `update.py`, `prune.py`) and saved results.
- [fluxprune/](fluxprune/README.md): optional lossy prepass that retains only the shape-carrying points of a series.
- [experimental/](experimental/): historical codec exploration and public dataset benchmark scripts (reference only; not covered by main package guarantees).

## Related work

- [Gorilla](https://www.vldb.org/pvldb/vol8/p1816-teller.pdf) (VLDB 2015) and [Chimp](https://www.vldb.org/pvldb/vol15/p3058-liakos.pdf) (VLDB 2022): lossless XOR float64 time-series codecs.
- [ALP](https://doi.org/10.1145/3626717) ([code](https://github.com/cwida/ALP)) (SIGMOD 2024): lossless float compression via decimal detection, the closest relative to fluxcode's decimal grids.
- [Bitshuffle](https://github.com/kiyo-masui/bitshuffle) ([paper](https://arxiv.org/abs/1503.00638)) and [Blosc](https://www.blosc.org/): bit- and byte-shuffle filters in front of general-purpose compressors.
- [FLAC](https://www.rfc-editor.org/rfc/rfc9639#name-fixed-predictor-subframe) and [Shorten](https://en.wikipedia.org/wiki/Shorten_(file_format)): fixed polynomial predictors for integer residual coding.

## Development

```sh
make init          # install locked root and experimental environments
make check         # CI checks: ruff check/format, experimental smoke, mypy --strict, ty, offline pytest
make check-rust    # rustfmt, clippy, and pure-Rust fluxcode_core unit & fuzz tests
make fuzz-smoke    # Rust core property/mutation fuzzing + Python differential fuzzing
make test          # offline unit test suite
make test-public   # opt-in tests against downloaded public datasets
make datasets      # download & verify public real-world datasets (honors FLUXCODE_DATA_DIR)
make public-bench  # benchmark fluxcode on public datasets
make public-report # render public dataset HTML/SVG report
make series-report # render multi-series packing HTML/SVG report
uv run python bench/bench_gb.py --gib 0.05  # quick synthetic benchmark (full run is 1 GiB)
```

### Code layout

- `rust/crates/fluxcode-core/`: pure-Rust codec (zero Python dependencies) — wire format, NEON/SSE2 SIMD bit-plane transpose, noise floor, grid/rational detection, predictor/residuals, timestamps, time rounding, body splicing, encoder, decoder, and time-block updates.
- `rust/crates/fluxcode-py/`: thin PyO3 + `rust-numpy` extension (`fluxcode_rs`) releasing the GIL across all codec calls.
- `rust/fuzz/`: `cargo-fuzz` (libFuzzer) targets for raw/recompressed decode, round-trip, and update/splice fuzzing.
- `fluxcode/_api.py`, `_types.py`, `_args.py`, `_group.py`, `_time_blocks.py`, `_compress.py`, `_format.py`: public Python API, validation, and thin wrappers over `fluxcode_rs`.
- `fluxcode/_reference_decoder.py`: standalone pure-Python/NumPy reference decoder ("living spec", companion to [docs/SPEC.md](docs/SPEC.md)).
- `fluxcode/verify.py` (with `_verify_common.py`, `_verify_decode.py`, `_verify_times.py`, `_verify_values.py`): independent guarantee verifier (`ENCODER.md §6`) backed by `_reference_decoder.py`.

## License

[MIT](LICENSE). Copyright (c) 2026 Garry Boyer.
