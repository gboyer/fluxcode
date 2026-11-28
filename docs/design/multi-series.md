# Tagged multi-series block groups: design and final status

Status: **implemented** (2026-11-28) on branch `multi-series-prod`.
Evidence: `bench/MULTISERIES_RESULTS.md` (production Rust codec) and `bench/MULTISERIES_results.json`.

## Goal

One block group can hold many tagged series (`TI-123A`, `PLANT1.U3.PIC-304A.SP`,
hundreds of them, each with one or more blocks), so a caller can store a plant's tags for
an hour or a day as one row. The caller doesn't have to group series by shape: the encoder
handles mixtures of temperature, pressure, flow, vibration, status and other sensors, and
some loss against storing a few very unlike channels separately is accepted.

Tagged groups are part of the Rust codec (`fluxcode-core`), so they're usable from any
language without Python; the Python package exposes them, and the Python reference decoder
reads them.

## Wire format

Untagged groups are unchanged, byte for byte. A tagged group differs in three places:

1. **Header:** Flags bit 5 (`0x20`, `GROUP_FLAG_SERIES`) marks a tagged group and adds 2
   little-endian bytes (`num_series: u16`, `1..=65,535`) for a 10-byte header. Bits 6–7
   remain reserved (`0xC0`).
2. **Series table (start of the body, inside the zstd frame):** `series_block_counts`
   (`2 × num_series` bytes, byte-planed `uint16`, summing to `num_blocks`), followed by
   `series_tags` (each tag's UTF-8 bytes + `0x00`; unique, 1..=255 bytes, no NUL).
3. **Per-series time chain:** `time_starts` restarts at the first block of every series
   (absolute `int64` for each series' first non-empty block, `uint64` increases within
   series; `group_time_step` divides increases and `time_steps`).
4. **Pre-decompression bounds:** add `num_series × 4` min and `num_series × 258` max.

## Encoder & Flush Policy

- **Series order:** `"shape"` (default: O(n) 17-bin residual bit-width histogram
  `(p95, mean, tag)`), `"tag"`, or `"input"`.
- **Three-part flush policy (fixed constants, all effort levels 1–9):**
  1. Always flush a zstd block after the series table in tagged groups.
  2. `FLUSH_MIN_PLANE_BYTES = 1024`: enable plane flushes at every effort level when a
     residual plane is at least 1 KiB.
  3. `SERIES_FLUSH_MIN_BYTES = 16384`: flush at series boundaries inside each residual
     plane when both sides are at least 16 KiB.
- **Multi-series layout heuristic:** `TAGGED_BYTE_PLANES_MAX_SHARE = 0.35` for groups with
  `num_series > 1` (vs `BYTE_PLANES_MAX_SHARE = 0.01` for single-series groups), eliminating
  the effort 1–2 mixed-group regression on appliances and deadband mixes.
- **Zero-copy body assembly:** `write_body_from_series` writes directly from per-series
  encoded columns in stored order into the flat body buffer without an intermediate
  group-sized concatenation copy.

## API

- Rust (`fluxcode-core`): `encode_tagged_group`, `TaggedSeries`, `SeriesOrder::{Input, Tag, Shape}`,
  `SeriesTable`, `EncodedTaggedGroup`, `DecodedGroup.series: Option<SeriesTable>`,
  `encode_time_blocks(..., tag)`.
- Python (`fluxcode`): `encode_tagged`, `tag=` on `encode_group` / `encode_blocks` /
  `encode_time_blocks`, lazy `DecodedGroup.series() -> Mapping[str, DecodedGroup]`,
  single-series tag preservation in `update` / `update_time_blocks` / `replace_time_blocks`
  (multi-series updates rejected with `ValueError`).
