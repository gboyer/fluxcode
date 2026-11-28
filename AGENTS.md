# Fluxcode Agent Guidelines

## Project Layout & Boundaries
- **`fluxcode/` and `fluxprune/`**: Core Python packages shipped in wheels/sdists. `fluxcode/` is a thin Python API + pure-Python reference decoder (`_reference_decoder.py`) and `verify` suite over `fluxcode-rs` (zero `numba` in `fluxcode/`; `fluxprune/` still uses `numba`). Maintain strict typing (`mypy --strict`, `ty`).
- **`rust/`**: Cargo workspace containing `crates/fluxcode-core` (pure-Rust codec, zero Python deps), `crates/fluxcode-py` (`fluxcode-rs` PyO3 extension), and `fuzz/` (`cargo-fuzz` targets).
- **`bench/`**: Benchmark scripts and recorded `*_RESULTS.md` snapshots.
- **`experimental/`**: Separate `uv` project for exploration, public-dataset evaluation, and HTML/SVG report generation. Not packaged in releases.

## Python Environment
- Always use `uv` (`uv run`, `uv sync --locked`); do not invoke bare `python` or `pip`.
- For `experimental/`, run from `experimental/` or use `uv run --locked --project experimental ...`.

## Verification Checklist
Run before merging any change:
- **Standard CI checks**: `make check` (`ruff check`, `ruff format --check`, `experimental/` syntax/undefined-name lint + `experimental/smoke.py`, `mypy --strict fluxcode fluxprune rust/fluxcode_rs.pyi`, `ty check`, and offline `pytest`).
- **Rust checks** (required when touching `fluxcode/`, `rust/`, or encoding/decoding):
  - `make check-rust` (`cargo fmt --check`, `cargo clippy --all-targets -- -D warnings`, and `cargo test -p fluxcode_core`)
  - `make fuzz-smoke` (Rust core property/mutation fuzzing + Python differential fuzzing)
- **Public-dataset tests** (when touching the wire format, quantization, or public-dataset pipeline): `make test-public`.

## Docs, Benchmarks & Reports
- Keep documentation aligned with code changes:
  - Wire format -> `docs/SPEC.md` (companion to `fluxcode/_reference_decoder.py`)
  - Encoder architecture & heuristics -> `docs/ENCODER.md`, `docs/TUNING.md`
  - Benchmarks & throughput -> `docs/PERFORMANCE.md`, `bench/*_RESULTS.md`
- Regenerate affected reports in `experimental/report/` via:
  - `make public-report` (`experimental/make_public_report.py`)
  - `make series-report` (`experimental/make_series_report.py`)
  - `cd experimental && uv run python make_site.py` (overview `index.html` and rendered `spec.html`)
  - Topic-specific report generators as needed: `make_report.py`, `make_prune_report.py`, `make_rate_report.py`, `make_sdt_report.py`, `make_time_report.py`
