# fluxcode-rs

Full Rust implementation of the `fluxcode` encoder, decoder, timestamp codec, and binary-splicing
updates (`uv sync` from a checkout; or build here with `maturin develop --release`).

## Workspace layout

The `rust/` directory is a Cargo workspace split into two crates so the codec core can be reused
from Rust, C#, C/C++, or other languages without depending on Python:

- `crates/fluxcode-core` (`fluxcode_core`, `rlib`): pure-Rust codec depending only on `std` and
  `zstd-safe`. Implements the full wire format, NEON/SSE2 SIMD bit-plane packing and unpacking,
  white-noise estimation, binary/decimal/rational/GCD/tolerance grid selection, outlier and
  non-finite escaping, exact and rounded timestamps, decompression/decoding, and binary body
  splicing for `update`, `update_time_blocks`, and `replace_time_blocks`.
- `crates/fluxcode-py` (`fluxcode_rs`, `cdylib`): thin PyO3 + `rust-numpy` extension built as an
  `abi3` wheel (one wheel per platform for Python 3.10+). Validates NumPy slices under the GIL,
  releases the GIL via `Python::detach` for the entire operation, and delegates to `fluxcode_core`.

## Production backend and reference decoder

`fluxcode_rs` is the required production codec backend for `fluxcode` (handling `encode_group`,
`encode_blocks`, `encode`, `encode_time_blocks`, `decode_group`, `decode`, `update`,
`update_time_blocks`, and `replace_time_blocks`). A self-contained pure-Python reference decoder
lives in `fluxcode/_reference_decoder.py` and serves as the independent oracle for
`fluxcode.verify` and differential fuzzing.

> **Versioning policy:** `fluxcode` and `fluxcode-rs` are always developed and deployed in lockstep;
> no cross-version ABI compatibility is intended or promised. `INTERFACE_VERSION` is simply a guard
> against stale local builds (checked against `RUST_INTERFACE_VERSION` in `fluxcode/_compress.py`)
> and is bumped freely whenever the internal Python↔Rust boundary changes.

## Building and testing

```sh
cd rust
cargo fmt --check
cargo clippy --all-targets -- -D warnings
cargo test -p fluxcode_core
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
  layouts, timestamps, and extreme IEEE-754 values.
- `update_splice`: valid and mutated binary-splicing updates via `update_group`,
  `update_time_blocks`, and `replace_time_blocks`.

See [docs/PERFORMANCE.md](../docs/PERFORMANCE.md) for throughput and scaling benchmarks.
