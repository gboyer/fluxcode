# signewton.codec Format Specification

**signewton.codec** is a self-describing binary format for storing `float64` numeric series in variable-sized blocks, with optional exact `int64` timestamps.

- **Section 0** is an informative overview of the architecture and design rationale.
- **Sections 1–8** are the normative specification, ordered to match the top-to-bottom decode pipeline in [signewton/codec/_reference_decoder.py](../signewton/codec/_reference_decoder.py) so you can read the spec and the reference decoder side by side.
- [ENCODER.md](ENCODER.md) documents how the reference encoder selects grids, anchors, predictor orders, and error bounds.

---

## 0. Overview and design rationale

*This section is informative. Sections 1–8 are normative.*

A **block group** is a single self-contained binary blob (such as a database row or object-store chunk) holding up to 65,535 variable-sized **blocks** of `float64` samples, optionally paired with exact `int64` timestamps. Each block chooses its own quantization grid, polynomial predictor order, exception mask, and time cadence. Across the group, fields are stored column-by-column inside one Zstandard frame so shared structure compresses across blocks.

### Container and decode pipeline

```text
BLOCK GROUP CONTAINER
┌──────────────────────┬────────────────────────────────────────────────────┐
│ 8- or 10-byte header │ Zstandard frame (content size required, no chksum) │
│ (uncompressed)       │                                                    │
└──────────────────────┴─────────────────────────┬──────────────────────────┘
                                                 │ decompress (§1)
                                                 ▼
UNCOMPRESSED BODY (columnar, across all blocks, §2)
┌───────────────────────────────────────────────────────────────────────────┐
│ [Series table]        (if header flags bit 5 set, §2)                     │
│   series_block_counts | series_layouts | series_tags (NUL-terminated)     │
├───────────────────────────────────────────────────────────────────────────┤
│ Per-block metadata (byte-planed, 17 or 41 bytes/block, §3)                │
│   block_flags | block_sizes | grid_exponents | grid_scales | block_anchors│
│   [time_starts | time_steps | time_ref_quotients]   (if time_unit != 0)   │
├───────────────────────────────────────────────────────────────────────────┤
│ Per-sample planes (8-sample groups, ceil(n_b / 8) bytes/block/plane)      │
│   residual_planes        (16 bit planes or 2 byte planes, §5)             │
│   sample_code_planes     (2 bit planes, flagged blocks only, §4)          │
│   time_residual_planes   (32 or 64 bit planes, irregular blocks only, §6) │
├───────────────────────────────────────────────────────────────────────────┤
│ Trailers                                                                  │
│   escaped_values         (float64, byte-planed, 8 * E bytes, §4)          │
│   [group_time_step]      (uint64, 8 bytes, if header flags bit 4 set, §6) │
└───────────────────────────────────────────────────────────────────────────┘
```

### Companion map to `signewton/codec/_reference_decoder.py`

| Spec section | Reference decoder function(s) |
|---|---|
| §1 Header & decompression | `_parse_header_and_decompress` |
| §2 Body layout & plane geometry | `decode_detailed` (steps 1–2), `_parse_series_table`, `_read_col`, `_unpack_planes` |
| §3 Per-block metadata & grid modes | `_validate_metadata` |
| §4 Sample exception codes & escapes | `decode_detailed` (steps 3–4), `_unpack_planes` |
| §5 Residuals, integration & dequantization | `decode_detailed` (step 4), `_unpack_planes`, `_decode_block_values` |
| §6 Time axis & `group_time_step` | `_decode_times`, `decode_detailed` (step 5) |
| §7 Validation rules | All of the above |

### Design rationale

1. **Independent block groups of variable-sized blocks.** Block groups share no state, allowing random access and partial updates without decoding unrelated data. Blocks vary from `0` to `65,535` samples so encoders can align them to natural boundaries (hourly segments, regime changes, or gaps). Because the header and metadata are self-contained, decoders never need an external index or length sidecar.
2. **Fixed 16-bit grid indices with modular `2^16` differencing.** An unwrapped `k`-th finite difference of 16-bit integers requires up to `16 + k + 1` bits (20 bits at order 3). Constraining every quantized grid index `q` to `int16` (`[-32768, 32767]`) allows wrapping each difference modulo `2^16` and recovering `q` losslessly via `k` prefix sums modulo `2^16`. Prepending `k` implicit zeros folds the predictor startup state into the residual stream with no extra header.
3. **Four quantization grid modes.** Numeric series come from different domains that no single binary step covers cleanly:
   - **Power-of-two (`a + q · 2^e`)** handles native binary floats, arbitrary constant blocks, and lossy binary quantization.
   - **Decimal (`(K0 + q) · 10^p`)** handles decimal telemetry (such as `"12.345"`). Because IEEE-754 multiplication and division are correctly rounded, dividing an exact integer by an exact power of 10 reproduces the bit-identical `float64` of the parsed decimal text.
   - **Scaled power-of-two and scaled decimal (`(K0 + N · q) · B^p / D`)** handle ADC counts (such as `10 V / 4095`), affine unit conversions (such as `°C → °F`, `32 + 0.18·k = (1600 + 9k)·0.1 / 5`), and non-power-of-ten steps like `0.05` (`N = 5, D = 1, p = -2`) with a single IEEE-754 rounding.
4. **Bit planes, byte planes, and byte-planed metadata.** Zigzagged residuals cluster near zero, so transposing them into 16 bit planes groups high zero bits into contiguous all-zero planes that Zstandard compresses to a few bytes. When residuals are narrow (almost all `< 128`), the high byte is zero and Zstandard models the low byte better directly as bytes, so header flag bit 0 switches `residual_planes` to 2 byte planes and avoids bit transposition on decode. Multi-byte metadata columns are likewise byte-planed (byte 0 of all blocks, then byte 1, and so on) so Zstandard collapses shared high bytes while keeping every column offset a direct function of `num_blocks`.
5. **2-bit exception codes with run-length repeat.** A single `NaN`, `±inf`, sentinel value (such as `-9999`), or outlier would otherwise force a block to widen its grid step. Pulling exceptions out via 2-bit codes (`00` on-grid, `01` NaN, `10` escaped, `11` repeat escaped) preserves fine grids, stores runs of an identical sentinel only once, and costs zero bytes on blocks without exceptions.
6. **Zero per-sample overhead on regular clocks.** Each timed block factors out the GCD of its inter-sample deltas (`time_steps`) and subtracts a reference quotient (`time_ref_quotients`). Regular blocks have all-zero residuals and store zero per-sample bytes. Irregular blocks store zigzagged 64-bit residuals in 32 bit planes, escalating to 64 bit planes only on wide-time blocks that require them. When an entire group shares a coarse tick factor (such as whole seconds in nanosecond ticks), an optional 8-byte `group_time_step` trailer divides it out of `time_starts` deltas and `time_steps`.

---

## 1. Block groups, header, and decompression

*See `_parse_header_and_decompress` in [signewton/codec/_reference_decoder.py](../signewton/codec/_reference_decoder.py).*

A block group consists of an **uncompressed header** (8 bytes for an untagged group, 10 bytes for a tagged group) followed by **one Zstandard frame** containing the body. All multi-byte integers in the header and body are **little-endian**.

- **Cardinality limits:** A block group holds `0` to `65,535` blocks. Each block holds `0` to `65,535` samples (`_MAX_BLOCK_LEN = 0xFFFF`). Total `num_samples` MUST be at most `2^26` (`67,108,864`, `_MAX_GROUP_SAMPLES`) and at most `65,535 × num_blocks`. A tagged group holds `1` to `65,535` series (`num_series`).
- **Self-describing:** Decoding requires only the block group bytes; no external index or length sidecar is needed.
- **No sample-level padding:** Each block decodes to exactly its `n_b` samples. Only per-sample planes pad each block to an 8-sample group boundary (§2).

### Header layout (8 bytes untagged `<BBHI`; 10 bytes tagged `<BBHIH`)

| Byte offset | Field | Type | Description |
|---|---|---|---|
| `0` | `version` | `uint8` | Format version: `1` (`_FORMAT_VERSION`) |
| `1` | `flags` | `uint8` | Group flags bitmask (see below) |
| `2–3` | `num_blocks` | `uint16` | Number of blocks (`0` to `65,535`, total across all series) |
| `4–7` | `num_samples` | `uint32` | Total sample count (`0` to `2^26`): sum of `block_sizes` across all series |
| `8–9` *(bit 5)* | `num_series` | `uint16` | Number of tagged series (`1` to `65,535`; present iff header `flags` bit 5 is set) |

**Header `flags` byte:**

| Bits | Mask | Constant | Meaning |
|---|---|---|---|
| `0` | `0x01` | `_HDR_BYTE_PLANES` | On untagged groups (bit 5 clear): `0` = `residual_planes` uses 16 bit planes; `1` = 2 byte planes. On tagged groups (bit 5 set): MUST be `0` (per-series layouts live in `series_layouts`, §2) |
| `1–3` | `0x0E` | `_HDR_TIME_UNIT_MASK` | `time_unit` (§6): `0` = none, `1` = `s`, `2` = `ms`, `3` = `µs`, `4` = `ns` (`5–7` invalid) |
| `4` | `0x10` | `_HDR_GROUP_TIME_STEP` | `1` = 8-byte `group_time_step` trailer present (valid only when `time_unit != 0`) |
| `5` | `0x20` | `_HDR_SERIES` | `1` = tagged group: 2-byte `num_series` follows the 8-byte header and the body opens with the series table (§2) |
| `6–7` | `0xC0` | `_HDR_RESERVED` | Reserved; MUST be `0` |

### Zstandard frame and pre-decompression bounds

The Zstandard frame immediately follows the header (starting at byte 8 untagged, byte 10 tagged). It may use any compression level and block boundaries, MUST record its uncompressed content size in the frame header, and MUST NOT include a content checksum.

Before decompressing, a decoder MUST check that the frame's recorded `content_size` lies within `[min_size, max_size]` derived from the header (`num_series = 0` for an untagged group):

```text
has_time     = (time_unit != 0)
cols         = num_blocks × (17 + 24 × has_time)
layout_bytes = ceil(num_series / 8)
min_size     = num_series × 4 + layout_bytes + cols + 16 × ceil(num_samples / 8)
max_p        = min(num_samples, floor((num_samples + 7 × num_blocks) / 8))
max_size     = num_series × 258 + layout_bytes + cols + max_p × (18 + 64 × has_time) + 8 × num_samples + 8 × has_time
```

---

## 2. Uncompressed body layout and plane geometry

*See `decode_detailed` (steps 1–2), `_parse_series_table`, `_read_col`, and `_unpack_planes` in [signewton/codec/_reference_decoder.py](../signewton/codec/_reference_decoder.py).*

### 8-sample groups, padding, and plane-byte sums

- **8-sample groups:** In every per-sample plane, block `b` with `n_b` samples occupies `p_b = ceil(n_b / 8)` bytes in each bit plane, and `8 × p_b` bytes in each byte plane. An empty block (`n_b = 0`) has `p_b = 0`.
- **Padding:** When `n_b` is not a multiple of 8, bits `(n_b mod 8)` through `7` of the block's last byte in each bit plane (and samples `n_b .. 8 × p_b - 1` in byte planes) are padding. Writers MUST zero all padding bits and bytes; decoders MUST ignore them.
- **Block order:** Participating blocks appear sequentially in ascending block index order (`0 .. num_blocks - 1`).
- **Plane-byte sums** (matching `total_p`, `total_code_p`, `total_irreg_p`, `total_wide_p` in `decode_detailed`):
  - `P = Σ p_b` over all blocks
  - `P_codes = Σ p_b` over blocks with `block_flags` bit 3 set
  - `P_irregular = Σ p_b` over blocks with `block_flags` bit 4 set
  - `P_wide = Σ p_b` over blocks with `block_flags` bit 5 set

### Byte-planed columns (`_read_col`)

Every multi-byte metadata column (and `escaped_values`) stores `N` little-endian `w`-byte values in `w` byte planes: byte 0 (LSB) of all `N` entries, then byte 1 of all `N` entries, through byte `w - 1` (MSB):

```text
Entry i has bytes [b0_i, b1_i, ..., b{w-1}_i] (LSB to MSB):

  byte plane 0:   [ b0_0,     b0_1,     ..., b0_{N-1}     ]   (N bytes)
  byte plane 1:   [ b1_0,     b1_1,     ..., b1_{N-1}     ]   (N bytes)
  ...
  byte plane w-1: [ b{w-1}_0, b{w-1}_1, ..., b{w-1}_{N-1} ]   (N bytes)
```

### Series table (tagged groups, header flags bit 5)

When header `flags` bit 5 (`_HDR_SERIES`) is set, the uncompressed body begins with a **series table** of `table_bytes` bytes, followed immediately by `block_flags` and the remaining fields below (every column offset is computed relative to the end of the table):

| Field | Size (bytes) | Type / Layout | Contents |
|---|---|---|---|
| `series_block_counts` | `2 × num_series` | `uint16`, byte-planed | Number of blocks owned by each series; sum MUST equal `num_blocks` |
| `series_layouts` | `ceil(num_series / 8)` | bitmask, LSB-first | Per-series residual layout: bit `s mod 8` of byte `floor(s / 8)` is `1` for 2 byte planes or `0` for 16 bit planes (§5). Unused trailing bits `(num_series mod 8)..7` of the final byte MUST be `0` |
| `series_tags` | variable | NUL-terminated UTF-8 | For each series `0..num_series - 1`: its tag's UTF-8 bytes followed by `0x00` |

- Series `s` owns the next `series_block_counts[s]` blocks in stored order; a series may own `0` blocks.
- Each tag MUST be valid UTF-8, `1` to `255` bytes long (excluding its `0x00` terminator), contain no `0x00` byte, and be unique within the group.
- Series order is chosen by the writer; decoders return series in stored order.

### Body field order

The decompressed payload contains the following fields in exact order (after the optional series table above). Fields marked *(timed)* are present only when `time_unit != 0`.

| Field | Size (bytes) | Type / Layout | Contents |
|---|---|---|---|
| `block_flags` | `num_blocks` | `uint8` | Per-block flags byte (§3) |
| `block_sizes` | `2 × num_blocks` | `uint16`, byte-planed | Sample count `n_b` |
| `grid_exponents` | `2 × num_blocks` | `int16`, byte-planed | Grid exponent `e` or decimal power `p` (§3) |
| `grid_scales` | `4 × num_blocks` | `uint32`, byte-planed | `N \| (D << 16)` on scaled blocks; `0` on unscaled blocks (§3) |
| `block_anchors` | `8 × num_blocks` | `float64` or `int64`, byte-planed | Anchor `a` (power-of-two) or `K0` (decimal / scaled) (§3) |
| `time_starts` *(timed)* | `8 × num_blocks` | `int64` / `uint64`, byte-planed | First non-empty block start (`int64`), then start increases (`uint64`) (§6) |
| `time_steps` *(timed)* | `8 × num_blocks` | `int64`, byte-planed | Per-block GCD step (divided by `group_time_step` if header bit 4 set) (§6) |
| `time_ref_quotients` *(timed)* | `8 × num_blocks` | `uint64`, byte-planed | Reference quotient (§6) |
| `residual_planes` | `16 × P` | 16 bit planes or 2 byte planes | Zigzagged residuals `u` (§5) |
| `sample_code_planes` | `2 × P_codes` | 2 bit planes | 2-bit sample exception codes for blocks with bit 3 set (§4) |
| `time_residual_planes` *(timed)* | `32 × (P_irregular + P_wide)` | 32 + 32 bit planes | Zigzagged time residuals: planes `0–31` (irregular), then `32–63` (wide) (§6) |
| `escaped_values` | `8 × E` | `float64`, byte-planed | Escaped values; `E` = total count of `10` codes (§4) |
| `group_time_step` *(header bit 4)* | `8` | `uint64`, little-endian | Group-wide GCD time step `q >= 2` (§6) |

Exact uncompressed body size (`table_bytes = 0` for an untagged group):

```text
body_size = table_bytes + 17 × num_blocks + 16 × P + 2 × P_codes
          + (time_unit != 0) × (24 × num_blocks + 32 × (P_irregular + P_wide))
          + 8 × E
          + 8 × (header flags bit 4)
```

---

## 3. Per-block metadata and grid modes

*See `_validate_metadata` in [signewton/codec/_reference_decoder.py](../signewton/codec/_reference_decoder.py).*

### `block_flags` byte

| Bits | Mask | Constant | Meaning |
|---|---|---|---|
| `0–1` | `0x03` | `_BLK_ORDER_MASK` | Predictor order `k ∈ {0, 1, 2, 3}` (§5) |
| `2` | `0x04` | `_BLK_DECIMAL` | `0` = power-of-two grid; `1` = decimal grid |
| `3` | `0x08` | `_BLK_SAMPLE_CODES` | `1` = block has entries in `sample_code_planes` (§4) |
| `4` | `0x10` | `_BLK_IRREGULAR_TIME` | `1` = irregular times, with entries in `time_residual_planes` (requires `time_unit != 0`) |
| `5` | `0x20` | `_BLK_WIDE_TIME` | `1` = wide time residuals (64 bit planes instead of 32; requires bit 4) |
| `6` | `0x40` | `_BLK_SCALED` | `1` = scaled grid (combined with bit 2: scaled decimal; else scaled power-of-two) |
| `7` | `0x80` | `_BLK_RESERVED` | Reserved; MUST be `0` |

### Empty blocks (`n_b = 0`)

An empty block stores no samples. Its entries in `block_flags`, `grid_exponents`, `grid_scales`, `block_anchors`, and (if timed) `time_starts`, `time_steps`, and `time_ref_quotients` MUST all be `0`.

### Grid modes and anchors

Each on-grid sample is represented by a signed 16-bit **grid index** `q ∈ [-32,768, 32,767]` (`-2^15 <= q < 2^15`), spanning at most `2^16 - 1 = 65,535` grid steps per block. `block_flags` bits 6 and 2 select one of four grid modes:

| `bit 6` (scaled) | `bit 2` (decimal) | Grid mode | Exponent (`grid_exponents`) | Scale (`grid_scales`) | Anchor (`block_anchors`) | Exact mathematical value |
|---|---|---|---|---|---|---|
| `0` | `0` | **Power-of-two** | `e ∈ [-1074, 1023]` | `0` | Finite `float64` `a` | `a + q · 2^e` |
| `0` | `1` | **Decimal** | `p ∈ [-22, 22]` | `0` | `int64` `K0`, `\|K0\| < 2^52` | `(K0 + q) · 10^p` |
| `1` | `0` | **Scaled power-of-two** | `e ∈ [-1022, 970]` | `N, D ∈ [1, 65535]` | `int64` `K0`, `\|K0\| < 2^52` | `(K0 + N · q) · 2^e / D` |
| `1` | `1` | **Scaled decimal** | `p ∈ [-22, 0]` | `N, D ∈ [1, 65535]` with `D · 5^(-p) < 2^53` | `int64` `K0`, `\|K0\| < 2^52` | `(K0 + N · q) · 10^p / D` |

- **`grid_scales` packing:** On scaled blocks (bit 6 set), `N = scale & 0xFFFF` and `D = scale >> 16` (`1 <= N, D <= 65,535`). `N` and `D` need not be coprime. On unscaled blocks, `grid_scales` MUST be `0`. The column is always present for all blocks so metadata offsets depend only on `num_blocks`.
- **Scaled fine grid:** On a scaled grid, `K0` is an integer index on the fine grid `B^p / D` (`B = 10` if bit 2 is set, else `B = 2`), and each step of `q` advances by `N` fine-grid points. `K0` need not be a multiple of `N` (for example, `32 + 0.18·k` has `K0 = 1600 + 9c`, `N = 9`, `D = 5`, `p = -1`). With `D = 1`, a scaled grid is `N` times a decimal or binary grid (such as `0.05` with `N = 5, D = 1, p = -2`).
- **Single rounding:** Each mode defines exact mathematical values; `float64` rounding occurs only at final dequantization (§5).
- **Writer freedom:** Encoders may freely choose any valid grid mode, exponent, scale, predictor order, or anchor. Decoders MUST NOT require anchors to sit on a grid; any valid anchor decodes deterministically.

---

## 4. Sample exception codes and escaped values

*See `decode_detailed` (steps 3–4) and `_unpack_planes` in [signewton/codec/_reference_decoder.py](../signewton/codec/_reference_decoder.py).*

A block with `block_flags` bit 3 set codes individual samples off its quantization grid using a 2-bit code per sample:

| Code `(bit 1, bit 0)` | Constant | Meaning |
|---|---|---|
| `00` | — | On-grid: keep the dequantized value. |
| `01` | `_CODE_NAN` | `NaN`: replace with the canonical quiet `NaN` (`0x7FF8000000000000`). |
| `10` | `_CODE_ESCAPE` | Escaped: consume the next `float64` from `escaped_values` and save it as `last_escaped`. |
| `11` | `_CODE_REPEAT_ESCAPE` | Repeat escaped: replace with the block's `last_escaped` value. |

```text
sample_code_planes (for blocks with bit 3 set, 2 bit planes)
  plane 0 (bit 0):  [ blk ... (p_b bytes each) ]
  plane 1 (bit 1):  [ blk ... (p_b bytes each) ]
                        │
        combine bits ───▼───► 2-bit code per sample i (0..n_b - 1)
                              ├─ 00 ──► keep dequantized y[i]
                              ├─ 01 ──► canonical quiet NaN
                              ├─ 10 ──► pop next float64 from escaped_values ──► last_escaped
                              └─ 11 ──► reuse last_escaped (invalid before first 10 in block)
```

- **Bit-plane layout:** `sample_code_planes` stores bit plane 0 (code bit 0) across all blocks with bit 3 set in block order, followed by bit plane 1 (code bit 1). Within each plane, bit `k` (LSB = 0) of byte `i` is bit `j` of the code for sample `8i + k`. Empty (0 bytes) when no block sets bit 3.
- **`escaped_values`:** Holds raw IEEE-754 `float64` values (`±inf` or finite outliers) in block order, then sample order within each block, stored byte-planed (8 byte planes of `E` bytes each). `E` (`num_escapes`) is the total number of `10` codes across all blocks' actual samples (`0..n_b - 1`, ignoring padding bits).
- **Orphan repeat-escape:** Code `11` MUST NOT appear in a block before that block's first code `10`.
- **Placeholders:** Grid residuals at non-`00` positions are placeholders overwritten when codes are applied after dequantization (§5).

---

## 5. Residual unpacking, integration, and dequantization

*See `decode_detailed` (step 4), `_unpack_planes`, and `_decode_block_values` in [signewton/codec/_reference_decoder.py](../signewton/codec/_reference_decoder.py).*

### Unpacking `residual_planes`

For an **untagged** group, header flags bit 0 (`_HDR_BYTE_PLANES`) selects between two `16 × P`-byte layouts for `u[0..n_b - 1]`:

```text
BIT PLANES (header bit 0 = 0) — 16 planes × P bytes
  8 samples u[8i + 0..7] transpose into 1 byte per bit plane:
  bit k (LSB = 0) of byte i in plane j is bit j of u[8i + k].

  plane  0 (LSB): [ blk 0 (p_0 B) | blk 1 (p_1 B) | ... ]
  plane  1:       [ blk 0 (p_0 B) | blk 1 (p_1 B) | ... ]
  ...
  plane 15 (MSB): [ blk 0 (p_0 B) | blk 1 (p_1 B) | ... ]

BYTE PLANES (header bit 0 = 1) — 2 planes × 8*P bytes
  Each block b occupies 8*p_b bytes per plane (padded with 0 for s >= n_b):

  plane 0 (lo byte of u): [ blk 0 (8*p_0 B) | blk 1 (8*p_1 B) | ... ]
  plane 1 (hi byte of u): [ blk 0 (8*p_0 B) | blk 1 (8*p_1 B) | ... ]
```

For a **tagged** group (header flags bit 5 set), each series `s` selects its own layout via bit `s` of `series_layouts` (§2). Let `P_byte = Σ p_b` over blocks belonging to byte-plane series (`bit = 1`) and `P_bit = Σ p_b` over blocks belonging to bit-plane series (`bit = 0`), with `P_byte + P_bit = P`. `residual_planes` (still `16 × P` bytes total) stores the two classes consecutively:

```text
TAGGED GROUP MIXED LAYOUT — 16 × P_byte + 16 × P_bit = 16 × P bytes
  byte plane 0 (lo): [ byte-plane series' blocks in stored order (8*P_byte B) ]
  byte plane 1 (hi): [ byte-plane series' blocks in stored order (8*P_byte B) ]
  bit plane  0:      [ bit-plane series' blocks in stored order  (P_bit B)    ]
  ...
  bit plane 15:      [ bit-plane series' blocks in stored order  (P_bit B)    ]
```

When all series select byte planes (`P_bit = 0`) or all select bit planes (`P_byte = 0`), this reduces identically to the untagged byte-plane or bit-plane layout above.

### Modular `2^16` differencing and integration

On encode, with predictor order `k ∈ {0, 1, 2, 3}` (`block_flags` bits 0–1), `u` is the zigzagged modular `k`-th difference of `q` with `k` implicit leading zeros:

```text
# Prepend k zeros to q[0..n-1], take the k-th finite difference, keep the last n values:
r = k-th difference of (0, ..., 0, q[0], ..., q[n-1])
    # k = 0: r[i] = q[i]
    # k = 1: r[0] = q[0],  r[i] = q[i] - q[i-1]
    # k = 2: r[0] = q[0],  r[1] = q[1] - 2*q[0],
    #        r[i] = q[i] - 2*q[i-1] + q[i-2]
    # k = 3: r[0] = q[0],  r[1] = q[1] - 3*q[0],  r[2] = q[2] - 3*q[1] + 3*q[0],
    #        r[i] = q[i] - 3*q[i-1] + 3*q[i-2] - q[i-3]

v = ((r + 32768) mod 2^16) - 32768        # wrap r mod 2^16 into signed int16
u = ((v << 1) XOR (v >> 15)) & 0xFFFF     # zigzag encode int16 -> uint16 (arithmetic >>)
```

On decode (`_decode_block_values`), reverse the transform to recover `q[0..n_b - 1]` losslessly:

```text
v[i] = (u[i] >> 1) XOR -(u[i] & 1)                # un-zigzag uint16 -> int16 (mod 2^16)
repeat k times:
    v = prefix_sum(v) mod 2^16                     # running sum, each partial sum mod 2^16
q[i] = ((v[i] + 32768) mod 2^16) - 32768           # signed int16: -32768 <= q[i] < 32768
```

### Dequantization to `float64`

Evaluate `y[i]` according to the block's grid mode (`block_flags` bits 6 and 2):

```text
power-of-two:         y[i] = a + q[i] · 2^e, rounded once, clamped to [-DBL_MAX, +DBL_MAX]
decimal (p < 0):      y[i] = float64(K0 + q[i]) / 10^(-p)
decimal (p >= 0):     y[i] = float64(K0 + q[i]) · 10^p
scaled decimal:       y[i] = float64(K0 + N · q[i]) / (D · 10^(-p))       (p <= 0)
scaled power-of-two:  y[i] = (float64(K0 + N · q[i]) · 2^e) / D           (-1022 <= e <= 970)
```

- **Decimal single rounding:** `|K0 + q[i]| < 2^52 + 2^15 < 2^53` is exact in `float64`, and `10^|p|` is exact in `float64` for `|p| <= 22`. A single IEEE-754 multiplication or division therefore yields the `float64` nearest `(K0 + q[i]) · 10^p` (bit-identical to parsing its decimal text).
- **Scaled single rounding:** `|K0| < 2^52` and `|N · q[i]| <= 65535 × 32768 < 2^31`, so `K0 + N · q[i]` is exact in `float64` (`< 2^53`).
  - On a **scaled decimal** grid, validation guarantees `D · 5^(-p) < 2^53` (§7), so `D · 10^(-p)` is an exact `float64` and the division rounds once.
  - On a **scaled power-of-two** grid, `-1022 <= e <= 970` ensures `float64(K0 + N · q[i]) · 2^e` is normal and non-overflowing (`2^53 · 2^970 < 2^1024`), so the division by `D` rounds once.
- **Overflow-safe clamping for power-of-two grids (`e >= 971`):**
  - For `e < 971`, `a + q[i] · 2^e` cannot overflow to `±inf` (any excess beyond `±DBL_MAX` is less than half an ulp of `DBL_MAX`); evaluate `a + q[i] · 2^e` directly.
  - For `e >= 971`, `q[i] · 2^e` can overflow even when `a + q[i] · 2^e` is finite, and a quantized sample near `±DBL_MAX` can reconstruct up to half a step past `±DBL_MAX`. Evaluate at half scale:
    ```text
    if q[i] == 0:
        y[i] = a                                   # avoid rounding a/2 when a is subnormal
    else:
        y[i] = clamp(2.0 · (a / 2.0 + q[i] · 2^(e - 1)), -DBL_MAX, +DBL_MAX)
    ```
    This is bit-identical to `a + q[i] · 2^e` wherever the latter is finite.

After dequantizing `y[0..n_b - 1]`, if `block_flags` bit 3 is set, overlay the block's 2-bit sample exception codes (§4).

---

## 6. Time axis and `group_time_step`

*See `_decode_times` and `decode_detailed` (step 5) in [signewton/codec/_reference_decoder.py](../signewton/codec/_reference_decoder.py).*

Timestamps are optional. When `time_unit = 0` in header flags (§1), the body omits all time fields and decodes with `times = None`.

### Ticks and units

Timestamps are naive signed `int64` ticks since `1970-01-01T00:00:00`, in one of the Arrow / NumPy `datetime64` units encoded in header flags bits 1–3 (`_TIME_UNITS`):

| Code | Unit | NumPy / Arrow unit | `int64` range around 1970 |
|---|---|---|---|
| `0` | *(none)* | — | No time axis |
| `1` | `s` | `datetime64[s]` | `± 2.9 × 10^11` years |
| `2` | `ms` | `datetime64[ms]` | `± 2.9 × 10^8` years |
| `3` | `µs` | `datetime64[us]` | `± 292,000` years |
| `4` | `ns` | `datetime64[ns]` | `± 292` years (1677–2262) |

- **No `NaT`:** `INT64_MIN` (`-2^63`) is never a valid timestamp.
- **Naive UTC:** The format stores no time zone. Store UTC; local times can repeat or skip across DST transitions and violate monotonicity.
- **Unit-independent storage:** Per-block `time_steps` and `group_time_step` absorb coarse cadences, so storage cost does not depend on `time_unit`.
- **Structural monotonicity:** Because within-block deltas and between-block start increases are unsigned, every valid timed block group has non-decreasing timestamps within each block and non-decreasing start times across non-empty blocks.

### Per-block time representation

Every block has entries in `time_starts`, `time_steps`, and `time_ref_quotients`. For a block with `n_b >= 2` samples:

- `time_step` is the GCD of the inter-sample deltas `time[i] - time[i - 1]` for `i = 1..n_b - 1`.
- Each sample `i > 0` has an unsigned **quotient** `quotient[i] = (time[i] - time[i - 1]) / time_step`.
- Each quotient is represented as `(time_ref + residual) mod 2^64`.

| Block kind | `block_flags` bits 4, 5 | `time_step` | `time_ref_quotients` | `time_residual_planes` |
|---|---|---|---|---|
| **Empty (`n_b = 0`)** | `0, 0` | `0` | `0` | None (0 bytes); skipped in `time_starts` chain |
| **1-sample (`n_b = 1`)** | `0, 0` | `0` | `0` | None (0 bytes) |
| **Regular (`n_b >= 2`, constant delta)** | `0, 0` | Common delta (`0` if all equal; `1` if 2-sample delta `> INT64_MAX`) | `1` (`0` if all equal; the delta itself if 2-sample delta `> INT64_MAX`) | None (0 bytes) |
| **Irregular (32-bit)** | `1, 0` | GCD of deltas (`>= 1`; `1` if any delta `> INT64_MAX`) | Reference quotient (`uint64`) | 32 bit planes (`32 × p_b` bytes); all zigzagged residuals `< 2^32`; sample `0` residual is `0` |
| **Wide-time irregular (64-bit)** | `1, 1` | GCD of deltas (`>= 1`; `1` if any delta `> INT64_MAX`) | Reference quotient (`uint64`) | 64 bit planes (`64 × p_b` bytes); at least one sample has residual `>= 2^32`; sample `0` residual is `0` |

- **2-sample blocks** are always regular (bit 4 clear).
- **Deltas exceeding `INT64_MAX`:** If any inter-sample delta exceeds `INT64_MAX`, it cannot be represented as a signed `int64` GCD. The block sets `time_step = 1` so raw deltas are stored directly as quotients (or in `time_ref_quotients` for a 2-sample block).
- **Arbitrary `time_ref`:** On irregular blocks, any `uint64` value of `time_ref_quotients` decodes identically; see [ENCODER.md §4](ENCODER.md#4-time-axis) for how the reference encoder chooses it.
- **`time_residual_planes` layout:** Stores `zigzag((quotient - time_ref) mod 2^64)` per sample of each irregular block, with sample `0`'s residual fixed to `0`. Bit planes `0–31` appear first across all irregular blocks (bit 4 set) in block order (`p_b` bytes per block per plane), followed by bit planes `32–63` across all wide-time blocks (bit 5 set) in block order. Bit `k` of byte `i` is bit `j` of the residual for sample `8i + k`. Empty (0 bytes) when all blocks are regular.

### Group time step (`group_time_step`) and per-series time chains

In a tagged group (header flags bit 5 set), the `time_starts` chain **restarts at the first block of every series**: each series' first non-empty block stores its start as a signed `int64`, and its later non-empty blocks store unsigned `uint64` increases over the previous non-empty block *of the same series*. Non-decreasing timestamps are therefore required within each series only; series may overlap and start in any order. An untagged group is a single series, so this reduces to one chain across the group.

When header flags bit 4 is set (valid only when `time_unit != 0`), the body ends with an 8-byte little-endian `uint64` trailer `group_step >= 2` immediately after `escaped_values`. Every stored start increase (each non-empty block's `time_starts` entry after its series' first non-empty block) and every block's `time_steps` entry is stored divided by `group_step`; the decoder multiplies them back by `group_step`. Each series' first non-empty block's absolute start is not divided.

### Reconstructing timestamps (`_decode_times`)

1. **Unscale by `group_time_step`:** If header flags bit 4 is set, multiply every stored `time_starts` increase (non-empty blocks after their series' first) and every `time_steps` entry by `group_step`, rejecting any 64-bit overflow (§7).
2. **Running start sum:** Within each series, the first non-empty block's `time_starts` entry is its signed `int64` start timestamp. Each subsequent non-empty block in the same series adds its unsigned `uint64` delta to the previous non-empty block's start. Empty blocks are skipped.
3. **Sample 0:** `time[0] = start`.
4. **Samples `i = 1..n_b - 1`:**
   - On a **regular** block (`block_flags` bit 4 clear): `time[i] = start + i · time_ref · time_step`.
   - On an **irregular** block (`block_flags` bit 4 set): unpack `t_res[0..n_b - 1]` (32 bit planes, plus planes `32–63` if bit 5 is set), compute:
     ```text
     quotient[i] = (time_ref + unzigzag64(t_res[i])) mod 2^64
     time[i]     = start + time_step · (quotient[1] + ... + quotient[i])
     ```
     where `unzigzag64(r) = (r >> 1) XOR -(r & 1)` in 64-bit arithmetic.

All timestamp arithmetic is exact in 64 bits. A decoder MUST reject the block group if any intermediate or final timestamp exceeds `INT64_MAX` (§7).

---

## 7. Validation rules

A conforming decoder MUST reject a block group if any condition below holds:

| Category | Reference decoder | Rejection condition |
|---|---|---|
| **Header** | `_parse_header_and_decompress` | Payload shorter than 8 bytes (or 10 bytes if bit 5 is set); `version != 1`; header `flags` bits `6–7` non-zero; `time_unit > 4`; header `flags` bit 4 set when `time_unit == 0`; header `flags` bit 5 set with `num_series == 0` or with bit 0 (`_HDR_BYTE_PLANES`) set; `num_samples > 2^26`; or `num_samples > 65,535 × num_blocks`. |
| **Pre-decompression frame size** | `_parse_header_and_decompress` | Zstandard frame omits uncompressed content size, or `content_size` is outside `[min_size, max_size]` (§1). |
| **Series table** *(header bit 5)* | `_parse_series_table` | Body shorter than `2 × num_series + ceil(num_series / 8)`; `sum(series_block_counts) != num_blocks`; any unused padding bit in `series_layouts` is non-zero; any tag empty, unterminated, longer than 255 bytes, invalid UTF-8, or duplicated within the group. |
| **Body sizes** | `decode_detailed` | `sum(block_sizes) != num_samples`, or decompressed body length does not equal the exact `body_size` (§2) once `block_flags`, `block_sizes`, and `E` are known. |
| **Empty blocks** | `_validate_metadata`, `_decode_times` | Any metadata column (`block_flags`, `grid_exponents`, `grid_scales`, `block_anchors`, or timed columns) is non-zero when `n_b == 0`. |
| **Per-block flags** | `_validate_metadata` | `block_flags` bit 7 is non-zero; bit 4 is set when `time_unit == 0`; or bit 5 is set without bit 4. |
| **Grid parameters** | `_validate_metadata` | `grid_exponents` outside mode range (§3); `grid_scales != 0` on an unscaled block; on a scaled block, `N == 0`, `D == 0`, or (scaled decimal) `D · 5^(-p) >= 2^53`; `block_anchors` is non-finite (`NaN` or `±inf`) on a power-of-two grid; or `\|K0\| >= 2^52` on a decimal or scaled grid. |
| **Sample codes & escapes** | `decode_detailed` | Any block has code `11` before its first code `10`; or `8 × E` (counting `10` codes over actual samples `0..n_b - 1` only, ignoring padding bits) does not match the `escaped_values` byte length. |
| **Group time step** | `decode_detailed`, `_decode_times` | Header bit 4 is set and `group_time_step < 2`, or multiplying any stored `time_starts` increase or `time_steps` entry by `group_time_step` overflows 64 bits. |
| **Time axis** *(when `time_unit != 0`)* | `_decode_times` | A series' first non-empty block's `time_starts` is `INT64_MIN`; within-series running sum of `time_starts` exceeds `INT64_MAX`; in a 1-sample block, `time_step != 0`, `time_ref != 0`, or bit 4 is set; `time_step < 0`, or `time_step < 1` in an irregular block; an irregular block's sample-0 time residual is non-zero; a wide-time block (bit 5 set) has all-zero residuals in bit planes `32–63` over its actual samples; or any intermediate or final decoded timestamp exceeds `INT64_MAX`. |

---

## 8. Test vectors, worked example, and conformance

### Bit-order test vector

A block with `u[3] = 0x0020` (bit 5 set) and `u[6] = 0x0400` (bit 10 set), and all other `u[i] = 0`, encodes in bit-plane mode as:

- byte 0 of plane 5 = `0b00001000` (`0x08`, bit 3 set)
- byte 0 of plane 10 = `0b01000000` (`0x40`, bit 6 set)
- all other plane bytes = `0x00`

### Worked example with a time axis

From `tests/test_time.py::test_worked_example_layout`:

- 20 samples in 3 blocks of sizes `8`, `8`, and `4` (`p_0 = 1`, `p_1 = 1`, `p_2 = 1`; `P = 3`, `P_codes = 0`, `P_irregular = 1`, `P_wide = 0`, `E = 0`).
- `ns` ticks (`time_unit = 4`, small values for readability).
- Bit planes forced (header flags bit 0 clear). *(The reference encoder's layout heuristic selects byte planes here, header flags `0x09`, because all-zero residuals tie.)*

```text
times   block 0: 1000 1010 1020 1030 1040 1050 1060 1070   regular
        block 1: 1080 1090 1100 1130 1140 1150 1160 1170   irregular (gap after 1100)
        block 2: 1180 1190 1200 1210                       regular
values  constant per block: 2.5, 2.25, 3.0   (power-of-two grid)
```

- **Header (8 bytes):** `01 08 03 00 14 00 00 00`
  - `version = 0x01`, `flags = 0x08` (`time_unit = 4` in bits 1–3), `num_blocks = 3`, `num_samples = 20` (`0x14`).
- **Body (203 bytes):** `17 × 3 + 16 × 3 + 24 × 3 + 32 × 1 = 203`.

```text
offset   field                 size  byte planes (3 bytes per plane: blocks 0, 1, 2)
0–2      block_flags           3     00 10 00 (bit 4 set on block 1 only)
3–8      block_sizes           6     plane 0 = 08 08 04, plane 1 = 00 00 00
9–14     grid_exponents        6     exponent 0 (constant blocks): all 00
15–26    grid_scales           12    0 (unscaled): all 00
27–50    block_anchors         24    raw float64 bits 0x4004..., 0x4002..., 0x4008...:
                                     planes 0–5 = 00 00 00, plane 6 = 04 02 08, plane 7 = 40 40 40
51–74    time_starts           24    stored 1000, 80, 100:
                                     plane 0 = E8 50 64, plane 1 = 03 00 00, planes 2–7 = 00 00 00
75–98    time_steps            24    10, 10, 10: plane 0 = 0A 0A 0A, planes 1–7 = 00 00 00
99–122   time_ref_quotients    24    1, 1, 1: plane 0 = 01 01 01, planes 1–7 = 00 00 00
123–170  residual_planes       48    16 bit planes × 3 bytes (all 00; block 2's last 4 bits padding)
171–202  time_residual_planes  32    block 1 (32-bit irregular: planes 0–31 only):
                                     quotients [1, 1, 3, 1, 1, 1, 1] from sample 1, time_ref = 1
                                     -> residuals [0, 0, 0, 2, 0, 0, 0, 0]
                                     -> zigzagged [0, 0, 0, 4, 0, 0, 0, 0]
                                     -> plane 2 = 0x08, all other planes = 0x00
```

### Exactly representable values

What the wire format can represent bit-for-bit (encoder guarantees are documented in [ENCODER.md §6](ENCODER.md#6-guarantees)):

- **Power-of-two grids:** Any block whose finite values have the form `a + q · 2^e` with finite `float64` `a`, `e ∈ [-1074, 1023]`, and `q ∈ [-32,768, 32,767]`. Covers every constant finite `float64` block (`q = 0`, `a` = value) and every binary grid spanning at most `65,535` steps.
- **Decimal grids:** Any block whose finite values have the form `(K0 + q) · 10^p` with `p ∈ [-22, 22]`, `|K0| < 2^52`, and `q ∈ [-32,768, 32,767]`. Each sample decodes to the `float64` nearest the decimal (bit-identical to parsing its decimal text).
- **Scaled grids:** Any block whose finite values have the form `(K0 + N · q) · B^p / D` with `N, D ∈ [1, 65,535]`, `|K0| < 2^52`, `q ∈ [-32,768, 32,767]`, and either `B = 2, e ∈ [-1022, 970]` or `B = 10, p ∈ [-22, 0]` with `D · 5^(-p) < 2^53`. Each sample decodes to the `float64` nearest the rational.
- **Non-finite values:** `+inf` and `-inf` decode bit-for-bit via `escaped_values`. `NaN` decodes as the canonical quiet `NaN`; sign and payload bits are not preserved.
- **Negative zero:** `-0.0` on a grid decodes as `+0.0` (numerically equal; sign bit not preserved).
- **Timestamps:** Any non-decreasing sequence of `int64` ticks other than `INT64_MIN`, in `s`, `ms`, `µs`, or `ns`, decodes to the exact same ticks in the same unit.

### Conformance criteria

A decoder conforms to this specification when it satisfies all five criteria:

1. **Bit order:** Decodes the bit-order test vector above.
2. **Writer-choice independence:** Decodes any valid block group identically regardless of predictor order, grid mode, unsnapped finite anchor, or `time_ref_quotients` chosen by the writer.
3. **Self-describing input:** Requires only the block group bytes and returns `num_samples` samples along with each block's size (and `tags` and `series_block_counts` for tagged groups).
4. **Validation:** Rejects every condition listed in §7.
5. **Time axis:** Decodes the worked example above byte-for-byte.

See [signewton/codec/_reference_decoder.py](../signewton/codec/_reference_decoder.py) for the executable reference decoder, and [ENCODER.md §7](ENCODER.md#7-conformance-tests) for the reference encoder's conformance tests.

---

## References

Informative background on the techniques used in this format:

- Fixed polynomial predictors (§5): Shorten and FLAC fixed predictors, [RFC 9639 §9.2.5](https://www.rfc-editor.org/rfc/rfc9639#name-fixed-predictor-subframe).
- Zigzag encoding (§5, §6): [Protocol Buffers encoding](https://protobuf.dev/programming-guides/encoding/#signed-ints).
- Bit-shuffle (§2, §5): [bitshuffle](https://github.com/kiyo-masui/bitshuffle); K. Masui et al., [arXiv:1503.00638](https://arxiv.org/abs/1503.00638).
- Zstandard (§1): [RFC 8878](https://www.rfc-editor.org/rfc/rfc8878).
- IEEE 754 binary64 and correctly rounded arithmetic (§5): [double-precision floating-point format](https://en.wikipedia.org/wiki/Double-precision_floating-point_format).
