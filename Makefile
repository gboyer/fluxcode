.PHONY: help init datasets public-bench public-report series-report pipeline-report test test-public check check-rust fuzz-smoke

help: ## Show available targets
	@awk 'BEGIN {FS = ":.*## "} /^[a-zA-Z0-9_-]+:.*## / {printf "  %-15s %s\n", $$1, $$2}' $(MAKEFILE_LIST)

init: ## Install locked root and experimental Python environments
	uv sync --locked
	cd experimental && uv sync --locked

datasets: ## Download and verify public real-world datasets (honors SIGNEWTON_DATA_DIR)
	uv run python experimental/public_datasets/download.py

public-bench: ## Benchmark signewton.codec on public datasets and write RESULTS.md + results.json
	uv run python experimental/public_datasets/analyze.py --verify \
		--out experimental/public_datasets/RESULTS.md \
		--json experimental/public_datasets/results.json

public-report: ## Render experimental/report/values.html (+ public.html redirect) and SVGs
	cd experimental && uv run python make_public_report.py

series-report: ## Render experimental/report/series.html and series-*.svg from bench/MULTISERIES_results.json
	cd experimental && uv run python make_series_report.py

pipeline-report: ## Render experimental/report/pipeline.html and pipeline-*.svg (All Together)
	cd experimental && uv run python make_pipeline_report.py

test: ## Run offline unit test suite (excludes public_data)
	uv run pytest

test-public: ## Run opt-in public-dataset verification tests
	uv run pytest -o addopts="" -m public_data

check: ## Run CI-equivalent checks (ruff, experimental smoke, mypy, ty, offline pytest)
	uv run ruff check
	uv run ruff format --check
	uv run ruff check --isolated --select E9,F63,F7,F82 experimental
	uv run --locked --project experimental python experimental/smoke.py
	uv run mypy --strict signewton rust/signewton_rs.pyi
	uv run ty check
	uv run pytest

check-rust: ## Run Rust formatting, clippy, and pure-Rust core tests
	cd rust && cargo fmt --check && cargo clippy --all-targets -- -D warnings && cargo test -p signewton_codec

fuzz-smoke: ## Run time-boxed Rust core and Python differential fuzzing smoke pass
	cd rust && SIGNEWTON_FUZZ_ITERS=1000 cargo test --release -p signewton_codec --test roundtrip_and_fuzz
	SIGNEWTON_FUZZ_ITERS=400 uv run pytest tests/test_fuzz_diff.py -q
