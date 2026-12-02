# signewton-rs

Full Rust implementation of the `signewton.codec` encoder, decoder, timestamp codec, and binary-splicing
updates (`uv sync` from a checkout; or build here with `maturin develop --release`).

## Workspace layout

The `rust/` directory is a Cargo workspace split into two crates so the codec core can be reused
from Rust, C#, C/C++, or other languages without depending on Python:

- `crates/signewton-codec` (`signewton_codec`, `rlib`): pure-Rust codec depending only on `std` and
  `zstd-safe`. Implements the full wire format, NEON/SSE2 SIMD bit-plane packing and unpacking,
  white-noise estimation, binary/decimal/rational/GCD/tolerance grid selection, outlier and
  non-finite escaping, exact and rounded timestamps, decompression/decoding, and binary body
  splicing for `update`, `upsert`, `split_tagged`, and `concat`.
- `crates/signewton-py` (`signewton_rs`, `cdylib`): thin PyO3 + `rust-numpy` extension built as an
  `abi3` wheel (one wheel per platform for Python 3.10+). Validates NumPy slices under the GIL,
  releases the GIL via `Python::detach` for the entire operation, and delegates to `signewton_codec`.

## Production backend and reference decoder

`signewton_rs` is the required production codec backend for `signewton.codec` (handling `encode_group`,
`encode_blocks`, `encode_tagged`, `encode`, `decode_group`, `decode`, `update`, `upsert`,
`split_tagged`, and `concat`). A self-contained pure-Python reference decoder
lives in `signewton/codec/_reference_decoder.py` and serves as the independent oracle for
`signewton.codec.verify` and differential fuzzing.

> **Versioning policy:** `signewton.codec` and `signewton-rs` are always developed and deployed in lockstep;
> no cross-version ABI compatibility is intended or promised. `INTERFACE_VERSION` is simply a guard
> against stale local builds (checked against `RUST_INTERFACE_VERSION` in `signewton/codec/_compress.py`)
> and is bumped freely whenever the internal Python↔Rust boundary changes.

## Quickstart (Rust)

`signewton_codec` exposes a standalone, ergonomic crate-root API (`Params`, `Effort`, `TimeUnit`,
`SeriesInput`, `TimeBlockSizing`, `encode_group`, `encode_tagged`, `decode_group`, `update`,
`upsert`, `split_tagged`, `concat`, `time_block_sizes`, and `contiguous_ranges`):

```rust
use signewton_codec::{
    contiguous_ranges, decode_group, encode_tagged, split_tagged, upsert, Effort, SeriesInput,
    SplitOptions, TaggedOptions, TimeUnit, UpsertOptions,
};

let ticks: Vec<i64> = (0..1000).map(|i| 1_700_000_000_000 + i * 100).collect();
let temp: Vec<f64> = (0..1000).map(|i| 20.0 + (i as f64 * 0.02).sin()).collect();
let pressure: Vec<f64> = (0..1000).map(|i| 101.3 + (i as f64 * 0.01).cos()).collect();

// Pack multiple tagged timed series into one compressed block group.
let group = encode_tagged(
    &[
        ("temp", SeriesInput::new(&temp, &ticks).with_tolerance(0.01)),
        ("pressure", SeriesInput::new(&pressure, &ticks)),
    ],
    TimeUnit::Millis,
    &TaggedOptions::default().with_effort(Effort::DEFAULT),
)?;

// Decode with zero-copy borrowed views per tag.
let decoded = decode_group(&group.payload)?;
let temp_view = decoded.series_by_tag("temp").unwrap();
assert_eq!(temp_view.values.len(), 1000);

// Demux losslessly and upsert a backfill window without re-quantizing untouched blocks.
let per_tag = split_tagged(&group.payload, Some(&["temp"]), &SplitOptions::default())?;
let backfill_t = &ticks[100..120];
let backfill_v = vec![22.5; 20];
let ranges = contiguous_ranges(backfill_t, None, None)?;
let updated = upsert(
    &per_tag[0].1,
    &backfill_v,
    backfill_t,
    &UpsertOptions::default().with_delete_ranges(&ranges),
)?;
```

## Building and testing

```sh
cd rust
cargo fmt --check
cargo clippy --all-targets -- -D warnings
cargo test -p signewton_codec
```

## Fuzzing

For fast, reproducible property and mutation fuzzing on stable Rust (no nightly toolchain
required), run the smoke suite from the repository root:

```sh
make fuzz-smoke
```

For coverage-guided libFuzzer runs (`rust/fuzz/` is excluded from the workspace so stable builds
remain unaffected), install `cargo-fuzz` and run inside `rust/` with a nightly toolchain.
`cargo +nightly fuzz run` enables AddressSanitizer by default (covering the `unsafe` SIMD kernels
in `planes.rs`) and can be seeded with a corpus directory of golden encoded payloads:

```sh
cd rust
cargo +nightly fuzz run decode_raw
```

Available targets:

- `decode_raw`: arbitrary raw byte slices passed directly to `decode_group`.
- `decode_body`: arbitrary 8-byte header + zstd-compressed arbitrary body to bypass zstd framing
  and stress header/layout/metadata/SIMD/escape/time decoding directly.
- `roundtrip`: structure-aware encode → decode round-trips over randomized `EncodeParams`,
  layouts, timestamps, and extreme IEEE-754 values, checking the documented guarantees (value and
  time error bounds, fixed point) rather than only that the payload decodes.
- `update_splice`: valid and mutated binary-splicing updates via `update_group` and `upsert_group`;
  valid upserts are checked against a naive model.

The guarantee checks live in `crates/signewton-codec/tests/common/guarantees.rs`, shared with the
cargo property tests. Its `KnownFixedPointIssue` lists the open fixed-point breaks it tolerates
(each reproduced by a strict xfail in `tests/test_fixed_point.py`). To print a crashing case for
triage, rerun its artifact with `SIGNEWTON_FUZZ_DUMP=1`.

See [docs/PERFORMANCE.md](../docs/PERFORMANCE.md) for throughput and scaling benchmarks.
