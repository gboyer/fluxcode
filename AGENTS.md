# SigNewton Agent Guidelines

## Project Layout & Boundaries
- **`signewton/`**: Core Python package shipped in wheels/sdists, containing `signewton.codec` (thin Python API + pure-Python reference decoder `_reference_decoder.py` and `verify` suite over `signewton-rs`, zero `numba`) and `signewton.prune` (cardinality reduction, uses `numba`). Maintain strict typing (`mypy --strict`, `ty`).
- **`rust/`**: Cargo workspace containing `crates/signewton-codec` (pure-Rust codec, zero Python deps), `crates/signewton-py` (`signewton-rs` PyO3 extension), and `fuzz/` (`cargo-fuzz` targets).
- **`bench/`**: Benchmark scripts and recorded `*_RESULTS.md` snapshots.
- **`experimental/`**: Separate `uv` project for exploration, public-dataset evaluation, and HTML/SVG report generation. Not packaged in releases.

## Python Environment
- Always use `uv` (`uv run`, `uv sync --locked`); do not invoke bare `python` or `pip`.
- For `experimental/`, run from `experimental/` or use `uv run --locked --project experimental ...`.

## Verification Checklist
Run before merging any change:
- **Standard CI checks**: `make check` (`ruff check`, `ruff format --check`, `experimental/` syntax/undefined-name lint + `experimental/smoke.py`, `mypy --strict signewton rust/signewton_rs.pyi`, `ty check`, and offline `pytest`).
- **Rust checks** (required when touching `signewton/codec/`, `rust/`, or encoding/decoding):
  - `make check-rust` (`cargo fmt --check`, `cargo clippy --all-targets -- -D warnings`, and `cargo test -p signewton_codec`)
  - `make fuzz-smoke` (Rust core property/mutation fuzzing + Python differential fuzzing)
- **Public-dataset tests** (when touching the wire format, quantization, or public-dataset pipeline): `make test-public`.

## Docs, Benchmarks & Reports
- Keep documentation aligned with code changes:
  - Wire format -> `docs/SPEC.md` (companion to `signewton/codec/_reference_decoder.py`)
  - Encoder architecture & heuristics -> `docs/ENCODER.md`, `docs/TUNING.md`
  - Benchmarks & throughput -> `docs/PERFORMANCE.md`, `bench/*_RESULTS.md`
- Regenerate affected reports in `experimental/report/` via:
  - `make public-report` (`experimental/make_public_report.py`)
  - `make series-report` (`experimental/make_series_report.py`)
  - `cd experimental && uv run python make_site.py` (overview `index.html` and rendered `spec.html`)
  - Topic-specific report generators as needed: `make_report.py`, `make_prune_report.py`, `make_rate_report.py`, `make_sdt_report.py`, `make_time_report.py`
