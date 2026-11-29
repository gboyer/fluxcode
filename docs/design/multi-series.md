# Tagged multi-series block groups

Status: merged on main (2026-11-28).
Evidence: `bench/MULTISERIES_RESULTS.md` (Rust codec), `experimental/multiseries/` on branch
`multi-series-exp` (layout study), and a parallel study on branch `multi-series`.

## Goal

One block group can hold many tagged series (`TI-123A`, `PLANT1.U3.PIC-304A.SP`, hundreds or
thousands of them, each with one or more blocks), so a caller can store a plant's tags for an
hour or a day as one row. The caller doesn't have to group series by shape: the encoder handles
mixtures of temperature, pressure, flow, vibration, status and other sensors, and accepts a small
loss (up to ~4% on strongly bimodal few-channel rigs) against storing a few very unlike channels
separately.

Tagged groups are part of the Rust codec (`fluxcode-core`), so they're usable from any language
without Python; the Python package exposes them, and the Python reference decoder reads them.

## Wire format

Untagged groups are unchanged, byte for byte. A tagged group differs in three places (normative
spec in [SPEC.md](../SPEC.md)):

### Header

- **Flags bit 5 (`0x20`): tagged group.** Bits 6–7 stay reserved.
- When bit 5 is set, the 8-byte header is followed by **`num_series`** (`uint16`, little endian,
  `1..=65,535`): the header is 10 bytes. `num_blocks` and `num_samples` keep their meaning: totals
  across all series.

### Series table (start of the body, inside the zstd frame)

| Field | Size | Contents |
|---|---|---|
| `series_block_counts` | `2 × num_series` | Blocks per series, `uint16`, byte-planed; they add up to `num_blocks` |
| `series_tags` | variable | Each series' tag: its UTF-8 bytes, then `0x00` |

- Series `s` owns the next `series_block_counts[s]` blocks, in stored order; a series can have 0
  blocks.
- Tags are non-empty, at most 255 bytes, contain no `0x00`, are valid UTF-8, and are unique within
  the group.
- The rest of the body follows the table unchanged: `block_flags`, `block_sizes`, … with every
  column offset computed from `num_blocks` as today, relative to the end of the table.
- Series order is the writer's choice; a decoder returns series in stored order.

### Time axis

- The `time_starts` chain **restarts at the first block of every series**: each series' first
  non-empty block stores its start as `int64`, and its later non-empty blocks store `uint64`
  increases over the previous non-empty block *of the same series*. An untagged group is one
  series, so this is today's rule.
- Non-decreasing timestamps are therefore required within each series only; series may overlap and
  start in any order.
- `group_time_step` divides every increase and every `time_step`, as today; series' first starts
  are not divided.

### Size bounds and validation

- Body size bounds (checked before decompressing) add the table: `num_series × 4` bytes minimum
  (two count bytes, one tag byte, the terminator) and `num_series × 258` maximum.
- A decoder rejects: bit 5 set with `num_series == 0` or a header shorter than 10 bytes; block
  counts that don't add up to `num_blocks`; an empty, unterminated, over-255-byte, non-UTF-8 or
  duplicate tag; and everything it rejects today, with the time-chain checks applied per series.

Cost: 2 header bytes, plus about 1.3–5 bytes per tag after compression (300 tags sorted by shape:
~0.4–1.5 KB).

## Encoder

### Series order: by residual shape

The reference encoder sorts series by the 95th-percentile, then the mean, bit width of their
zigzagged residuals (an O(n) 17-bin histogram), then by tag. Tag order is not the default: its
benefit depends on the naming convention and vanishes for unit-first names (`PLANT1.U1.TI-…`),
while shape order gains 0.7–7% over tag order on mixed sensors. Callers can ask for `"tag"` or
`"input"` order.

### Flushing: at every effort, gated by size

The Python GIL was the only reason flushes started at effort 5; the Rust codec has no such cost,
so:

1. **Plane flushes at every effort (1–9),** gated at `FLUSH_MIN_PLANE_BYTES = 1024`. Ungated,
   flushes make tiny groups (sparse tags) 16–23% larger; gated, flushing is never worse on the
   corpus and saves up to 6.3% on separate groups.
2. **A flush after the series table** (always): tag text gets its own entropy tables (−3.9 points
   on a small 8-series group, −0.8 on 1,000 sparse tags, never more than +0.1%).
3. **Series-boundary flushes** inside each residual plane, where both the segment since the
   previous cut and the rest of the plane are at least `SERIES_FLUSH_MIN_BYTES = 16384`. Large
   unlike series then get their own entropy tables, as separate groups would, with no format
   change.

Effort 4 results against **flushed** separate groups + raw tags (`bench/MULTISERIES_RESULTS.md`):

| scenario | tagged `shape` vs flushed separate |
|---|---:|
| 300 plant tags, 1 h | −5.0% |
| 300 plant tags, 10-min blocks | −6.0% |
| 244 deadband tags, 1 day | −1.2% |
| 1,000 sparse tags | −71.0% |
| plant + 7 CWRU vibration waveforms | −0.5% |
| UCI appliances (7 smooth + 1 noise) | −0.9% |
| real mix (hydraulic, CWRU, SKAB, appliances) | +1.0% |
| UCI hydraulic rig, 17 channels | +4.1% |

*(Note: flushing at every effort also shrank separate `plant-mix-exc-1d` by 6.3% and separate
`hydraulic-10cyc` by 3.9% compared to the earlier unflushed baseline.)*

### Unchanged

- One byte/bit-plane flag per group. Per-series plane mode would gain ~3.5 points on the hydraulic
  rig, but changes the format, decoder and fuzz surface; series-boundary flushes recover the
  entropy-table portion without that.
- Every block is encoded exactly as it would be on its own (verified in Rust and Python tests:
  every series of a tagged group decodes bit-for-bit like the same series encoded alone, including
  escaped values and timestamps).

## API

Rust (`fluxcode-core`):

- `encode_tagged_group(series: &[TaggedSeries], time_unit, time_error, params, …, order)` →
  `EncodedTaggedGroup { group: EncodedGroup, series_order }`, with
  `TaggedSeries { tag, samples, block_sizes, ticks, tolerance }` and `SeriesOrder::{Shape, Tag, Input}`.
- `split_tagged_group`, `concat_groups`, and `slice_group_blocks` copy encoded block columns
  verbatim via `body::copy_block_ranges` without decoding or re-quantizing.
- `write_body_from_series` serializes directly from per-series columns in `series_order` without an
  intermediate group-sized column copy (collecting escaped values across series into one trailer).
- `decode_group` returns `DecodedGroup { …, series: Option<SeriesTable> }`
  (`SeriesTable { tags, block_counts }`); `ParsedGroup` carries it too.

Python (`fluxcode`):

- `encode_tagged(series: Mapping[str, SeriesInput], params=Params(), *,
  block_sizing=TimeBlockSizing(), time_unit=None, effort=4, order="shape") -> EncodedGroup`, with
  `SeriesInput(values, times, block_sizes=None, absolute_tolerance=0.0)`, `tags`, and
  `series_block_counts` in stored order (per-block statistics are in stored block order).
- `split_tagged(payload, tags=None, *, effort=4, keep_tag=True) -> dict[str, bytes]`,
  `concat(payloads, *, effort=4) -> bytes`, `upsert(...) -> bytes`, `time_block_sizes(...)`, and
  `contiguous_ranges(...)`.
- `encode_group(..., tag=...)`, `encode_blocks(..., tag=...)`, and `encode_time_blocks(...,
  tag=...)`: a tagged series is a one-series tagged group, so the tag survives round-trips and
  single-series updates; without `tag` the group is untagged, as today.
- `DecodedGroup.tags`, `DecodedGroup.series_block_counts`, and lazy `DecodedGroup.series()`
  (`_SeriesView`, a read-only `Mapping[str, DecodedGroup]` that slices parent arrays on demand).
- `update`, `update_time_blocks`, and `replace_time_blocks` preserve the tag of a one-series group
  and reject groups of several series.

## Open issues

- **The byte/bit-plane heuristic at efforts 1–2 can pick the wrong layout for a whole mixed
  group:** the 1% wide-residual rule (`BYTE_PLANES_MAX_SHARE = 0.01`) can pick bit planes when a
  mostly smooth group contains one noise channel (e.g., `appliances-8` comes out ~10% larger at
  effort 1 than separate groups), while raising the threshold (e.g., to 35%) overfits and causes
  up to 18% regressions on synthetic mixes of narrow temperature/level channels + wide vibration
  channels. Effort 3–4 tries both layouts and isn't affected. A better tagged-group heuristic
  (or trying both layouts for tagged groups at efforts 1–2) remains future work.
- **Large-group encode speed:** encoding one multi-megabyte tagged group (`plant-mix-exc-1d`, 244
  tags / 3.43M samples) is still ~24–31% slower than encoding the 244 series as separate groups,
  likely due to zstd's larger `windowLog` on a ~55 MB input vs ~200 KB inputs (not yet profiled).
- **Updating groups of several series** (block replacement within a series, with the series table
  fixed) is deferred; nothing in the format prevents it.
- **Selective single-series decode in Rust:** the Rust decoder already decodes chosen blocks, so
  decoding only requested tags (after decompressing the frame) is straightforward to expose later.

## Rejected alternatives

| idea | result |
|---|---|
| Keep today's time chain across series (wrapping deltas) | +17 KB on a day of 300 archived tags: wrapped deltas defeat `group_time_step` |
| Front-coded tags | ≤ 2% on sparse groups only, 255-byte cap, more decoder code |
| Tags in a separate zstd frame | small groups only; needs a length field; the table flush gets the same |
| Block-flag bit marking a series' first block | same size as the counts column; no 0-block series |
| Sorted tags + permutation (data in shape order) | the permutation costs more than sorting saves |
| Blocks interleaved by time across series | +1.4–6% |
| Explicit timestamp dedup across series | zstd already removes identical time planes |
| Within-series anchor delta coding | ≤ 0.1% |
| Flushes only between series of different shape | loses most of the series-flush gain (appliances +4.8%, hydraulic +0.6%) |
| Fixed 35% wide-residual threshold for tagged groups at efforts 1–2 | fixes appliances, but regresses up to +18% on mixed narrow-temp + vibration groups |
