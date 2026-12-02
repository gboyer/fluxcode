// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Garry Boyer
//! Compression policy: residual layout selection (uniform and per-series), density- and
//! entropy-based zstd block flushing, and early-aborted candidate framing.

use std::sync::OnceLock;

use crate::bitpacking::{
    pack_mixed_residuals, to_bit_planes, wide_residual_fraction, wide_residual_slice, write_body,
};
use crate::format::{
    BlockColumns, GroupShape, BIT_PLANES, RESIDUAL_BYTES_PER_PLANE_BYTE, SAMPLES_PER_PLANE_BYTE,
};
use crate::planes;
use zstd_safe::zstd_sys::ZSTD_EndDirective::{self, ZSTD_e_end, ZSTD_e_flush};
use zstd_safe::{CCtx, CParameter, InBuffer, OutBuffer};

/// Inverse density threshold for flushing a zstd block after a residual plane: a plane is flushed
/// when strictly more than `1 / FLUSH_MIN_DENSITY` (1/16) of its bytes are non-zero.
pub const FLUSH_MIN_DENSITY: usize = 16;
/// Minimum byte length of a single residual plane for plane-level zstd flushes to be enabled.
/// Shorter planes are left unflushed so zstd block headers and tables don't outweigh tiny payloads.
pub const FLUSH_MIN_PLANE_BYTES: usize = 1024;
/// Minimum byte length on both sides of a series boundary inside a residual plane to earn a
/// series-boundary zstd flush.
pub const SERIES_FLUSH_MIN_BYTES: usize = 16_384;
/// Bit threshold (`2^BYTE_PLANES_BIT`) used by the layout heuristic to classify wide residuals.
pub const BYTE_PLANES_BIT: u32 = 7;
/// Maximum fraction of wide residuals for which the heuristic chooses byte planes over bit planes.
pub const BYTE_PLANES_MAX_SHARE: f64 = 0.01;
/// Minimum plane-byte length (64 × 8 = 512 samples, 1 KiB of residuals) for a series to run the
/// per-series zstd level-1 layout trial; shorter series fall back to the 1% wide-residual rule.
pub const TRIAL_MIN_PLANE_BYTES: usize = 64;
/// Zstd compression level used for per-series residual layout trials.
pub const TRIAL_ZSTD_LEVEL: i32 = 1;
/// Minimum order-0 entropy savings (in bytes) required for a series piece inside a residual plane to
/// trigger an entropy-based zstd block flush.
pub const ENTROPY_FLUSH_PENALTY_BYTES: usize = 64;

/// Chunk size (in bytes) for inner non-zero-byte summation when measuring plane density.
/// Keeping each inner sum bounded by 4096 allows auto-vectorization in `u32` lanes without overflow.
const DENSITY_CHUNK_BYTES: usize = 4096;

/// Policy controlling which residual layout(s) to compress.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ResidualLayout {
    /// Choose byte planes when fewer than `BYTE_PLANES_MAX_SHARE` of residuals reach
    /// `2^BYTE_PLANES_BIT`, otherwise choose bit planes (one layout compressed; applied per series
    /// on multi-series tagged groups).
    Heuristic,
    /// Compress both uniform byte-plane and bit-plane layouts and keep the smaller frame.
    Best,
    /// On multi-series tagged groups, choose each series' layout via a zstd level-1 trial (with
    /// `TRIAL_MIN_PLANE_BYTES` fallback to the heuristic) and place gated order-0 entropy flushes.
    /// On untagged and single-series groups, behaves identically to `Best`.
    PerSeries,
    /// On multi-series tagged groups, try both the `PerSeries` layout (entropy flushed) and both
    /// uniform layouts (density flushed), keeping the smallest frame (guarantees never larger than
    /// `Best` or `PerSeries`). On untagged and single-series groups, behaves identically to `Best`.
    BestPerSeries,
}

impl ResidualLayout {
    /// Parses a layout policy name (`"heuristic"`, `"best"`, `"per_series"`, or
    /// `"best_per_series"`).
    pub fn parse(name: &str) -> Result<Self, String> {
        match name {
            "heuristic" => Ok(ResidualLayout::Heuristic),
            "best" => Ok(ResidualLayout::Best),
            "per_series" => Ok(ResidualLayout::PerSeries),
            "best_per_series" => Ok(ResidualLayout::BestPerSeries),
            _ => Err(format!("unknown layout {name:?}")),
        }
    }

    /// Returns the canonical string name (`"heuristic"`, `"best"`, `"per_series"`, or
    /// `"best_per_series"`).
    pub const fn as_str(self) -> &'static str {
        match self {
            ResidualLayout::Heuristic => "heuristic",
            ResidualLayout::Best => "best",
            ResidualLayout::PerSeries => "per_series",
            ResidualLayout::BestPerSeries => "best_per_series",
        }
    }
}

// ======================================================================================
// Plane density & order-0 entropy flush placement
// ======================================================================================

/// Returns `true` when strictly more than `1 / FLUSH_MIN_DENSITY` of `plane`'s bytes are non-zero.
fn is_dense_plane(plane: &[u8]) -> bool {
    // Sum non-zero bytes in 4096-byte chunks so LLVM auto-vectorizes the inner loop in u32 lanes
    // without widening every byte to usize.
    let nonzero_bytes: usize = plane
        .chunks(DENSITY_CHUNK_BYTES)
        .map(|chunk| chunk.iter().map(|&byte| (byte != 0) as u32).sum::<u32>() as usize)
        .sum();
    nonzero_bytes * FLUSH_MIN_DENSITY > plane.len()
}

/// Computes byte offsets in a uniform `body` where zstd blocks should be flushed.
///
/// Returns an empty vector when `shape.num_plane_bytes == 0` or when a single residual plane is
/// shorter than `FLUSH_MIN_PLANE_BYTES`. Otherwise places a flush right after the metadata/time
/// prefix, flushes at series boundaries inside each residual plane when both sides are at least
/// `SERIES_FLUSH_MIN_BYTES`, and flushes after every dense residual plane.
fn flush_points(body: &[u8], shape: &GroupShape, byte_planes: bool) -> Vec<usize> {
    let num_plane_bytes = shape.num_plane_bytes;
    if num_plane_bytes == 0 {
        return vec![];
    }
    let start = shape.residual_start();
    let (plane_bytes, num_planes, unit) = if byte_planes {
        (
            SAMPLES_PER_PLANE_BYTE * num_plane_bytes,
            2,
            SAMPLES_PER_PLANE_BYTE,
        )
    } else {
        (num_plane_bytes, BIT_PLANES, 1)
    };
    if plane_bytes < FLUSH_MIN_PLANE_BYTES {
        return vec![];
    }
    let mut points = vec![start];
    for plane_idx in 0..num_planes {
        let plane_start = start + plane_idx * plane_bytes;
        let plane_end = plane_start + plane_bytes;
        if !shape.series_plane_starts.is_empty() && plane_bytes >= 2 * SERIES_FLUSH_MIN_BYTES {
            let mut last = plane_start;
            for &offset in &shape.series_plane_starts {
                let cut = plane_start + unit * offset;
                if cut - last >= SERIES_FLUSH_MIN_BYTES && plane_end - cut >= SERIES_FLUSH_MIN_BYTES
                {
                    points.push(cut);
                    last = cut;
                }
            }
        }
        if is_dense_plane(&body[plane_start..plane_end]) {
            points.push(plane_end);
        }
    }
    points
}

/// Computes density-based flush offsets for a mixed-plane residual section (`p_byte` byte-plane
/// groups followed by `p_bit` bit-plane groups).
fn density_flush_points_mixed(
    body: &[u8],
    res_start: usize,
    series_bounds: &[(usize, usize)],
    series_byte_planes: &[bool],
    p_byte: usize,
    p_bit: usize,
) -> Vec<usize> {
    if p_byte == 0 && p_bit == 0 {
        return vec![];
    }
    let byte_plane_len = SAMPLES_PER_PLANE_BYTE * p_byte;
    if byte_plane_len < FLUSH_MIN_PLANE_BYTES && p_bit < FLUSH_MIN_PLANE_BYTES {
        return vec![];
    }
    let mut points = vec![res_start];
    let mut pos = res_start;
    for (want_byte, section_p) in [(true, p_byte), (false, p_bit)] {
        if section_p == 0 {
            continue;
        }
        let (num_planes, unit) = if want_byte {
            (2, SAMPLES_PER_PLANE_BYTE)
        } else {
            (BIT_PLANES, 1)
        };
        let plane_len = unit * section_p;
        if plane_len < FLUSH_MIN_PLANE_BYTES {
            pos += num_planes * plane_len;
            continue;
        }
        // Collect interior series-boundary byte offsets within this layout class.
        let mut class_cuts = Vec::new();
        if plane_len >= 2 * SERIES_FLUSH_MIN_BYTES {
            let mut acc = 0usize;
            for (&(a, b), &is_byte) in series_bounds.iter().zip(series_byte_planes) {
                if is_byte == want_byte {
                    if acc > 0 {
                        class_cuts.push(acc);
                    }
                    acc += unit * (b - a);
                }
            }
        }
        for _ in 0..num_planes {
            let plane_end = pos + plane_len;
            if !class_cuts.is_empty() {
                let mut last = pos;
                for &rel in &class_cuts {
                    let cut = pos + rel;
                    if cut - last >= SERIES_FLUSH_MIN_BYTES
                        && plane_end - cut >= SERIES_FLUSH_MIN_BYTES
                    {
                        points.push(cut);
                        last = cut;
                    }
                }
            }
            if is_dense_plane(&body[pos..plane_end]) {
                points.push(plane_end);
            }
            pos = plane_end;
        }
    }
    points
}

/// Precomputed `c * log2(c)` lookup table for counts `0..=4096`, shared across threads.
fn nlog2n_table() -> &'static [f64; 4097] {
    static TABLE: OnceLock<[f64; 4097]> = OnceLock::new();
    TABLE.get_or_init(|| {
        let mut t = [0.0f64; 4097];
        for (c, slot) in t.iter_mut().enumerate().skip(1) {
            let cf = c as f64;
            *slot = cf * cf.log2();
        }
        t
    })
}

/// Evaluates `c * log2(c)` using the static lookup table for small counts.
#[inline(always)]
fn nlog2n(c: u64, table: &[f64; 4097]) -> f64 {
    if (c as usize) < table.len() {
        table[c as usize]
    } else {
        let cf = c as f64;
        cf * cf.log2()
    }
}

/// Incremental order-0 entropy tracker that decides whether a new piece of bytes should start a
/// fresh zstd block (paying `penalty` bytes for a new Huffman table).
struct EntropyFlusher {
    table: &'static [f64; 4097],
    count: [u32; 256],
    total: u64,
    sum_nlog2n: f64,
}

impl EntropyFlusher {
    fn new() -> Self {
        Self {
            table: nlog2n_table(),
            count: [0; 256],
            total: 0,
            sum_nlog2n: 0.0,
        }
    }

    /// Feeds `piece` into the current run. Returns `true` if splitting before `piece` saves
    /// strictly more than `penalty` bytes of order-0 entropy, resetting the run to `piece`.
    fn push(&mut self, piece: &[u8], penalty: usize) -> bool {
        if piece.is_empty() {
            return false;
        }
        let mut hist = [0u32; 256];
        let mut seen = [0u8; 256];
        let mut distinct = 0usize;

        if piece.len() >= 1024 {
            // 4-way interleaved tables avoid store-forwarding stalls on repeated bytes, and
            // all-zero 8-byte words skip the histogram completely.
            let mut four = [[0u32; 256]; 4];
            let mut zeros = 0u32;
            let (words, rest) = piece.as_chunks::<8>();
            for &word in words {
                let v = u64::from_le_bytes(word);
                if v == 0 {
                    zeros += 8;
                    continue;
                }
                four[0][v as u8 as usize] += 1;
                four[1][(v >> 8) as u8 as usize] += 1;
                four[2][(v >> 16) as u8 as usize] += 1;
                four[3][(v >> 24) as u8 as usize] += 1;
                four[0][(v >> 32) as u8 as usize] += 1;
                four[1][(v >> 40) as u8 as usize] += 1;
                four[2][(v >> 48) as u8 as usize] += 1;
                four[3][(v >> 56) as u8 as usize] += 1;
            }
            for &b in rest {
                four[0][b as usize] += 1;
            }
            for x in 0..256 {
                hist[x] = four[0][x] + four[1][x] + four[2][x] + four[3][x];
            }
            hist[0] += zeros;
            for (x, &c) in hist.iter().enumerate() {
                if c != 0 {
                    seen[distinct] = x as u8;
                    distinct += 1;
                }
            }
        } else {
            for &b in piece {
                let slot = &mut hist[b as usize];
                if *slot == 0 {
                    seen[distinct] = b;
                    distinct += 1;
                }
                *slot += 1;
            }
        }

        let symbols = &seen[..distinct];
        let mut own = 0.0f64;
        let mut merged = self.sum_nlog2n;
        for &sym in symbols {
            let h = u64::from(hist[sym as usize]);
            let r = u64::from(self.count[sym as usize]);
            own += nlog2n(h, self.table);
            merged += nlog2n(r + h, self.table) - nlog2n(r, self.table);
        }

        let n = piece.len() as u64;
        let total = self.total;
        let cut = total > 0 && piece.len() >= penalty && {
            let bits_merged = nlog2n(total + n, self.table) - merged;
            let bits_apart =
                (nlog2n(total, self.table) - self.sum_nlog2n) + (nlog2n(n, self.table) - own);
            bits_merged - bits_apart > 8.0 * penalty as f64
        };

        if cut {
            self.count = hist;
            self.total = n;
            self.sum_nlog2n = own;
        } else {
            for &sym in symbols {
                self.count[sym as usize] += hist[sym as usize];
            }
            self.total += n;
            self.sum_nlog2n = merged;
        }
        cut
    }
}

/// Computes order-0 entropy flush offsets across a mixed-plane residual section.
///
/// Mirrors the density flush short-plane gate: when neither layout class has a residual plane of
/// at least `FLUSH_MIN_PLANE_BYTES`, returns an empty vector so tiny groups stay unflushed.
fn entropy_flush_points_mixed(
    body: &[u8],
    res_start: usize,
    series_bounds: &[(usize, usize)],
    series_byte_planes: &[bool],
    p_byte: usize,
    p_bit: usize,
    penalty: usize,
) -> Vec<usize> {
    if p_byte == 0 && p_bit == 0 {
        return vec![];
    }
    if SAMPLES_PER_PLANE_BYTE * p_byte < FLUSH_MIN_PLANE_BYTES && p_bit < FLUSH_MIN_PLANE_BYTES {
        return vec![];
    }
    let mut cuts = vec![res_start];
    let mut flusher = EntropyFlusher::new();
    let mut pos = res_start;
    for (want_byte, section_p) in [(true, p_byte), (false, p_bit)] {
        if section_p == 0 {
            continue;
        }
        let (num_planes, unit) = if want_byte {
            (2, SAMPLES_PER_PLANE_BYTE)
        } else {
            (BIT_PLANES, 1)
        };
        let mut piece_lens = Vec::new();
        for (&(a, b), &is_byte) in series_bounds.iter().zip(series_byte_planes) {
            if is_byte == want_byte && b > a {
                piece_lens.push(unit * (b - a));
            }
        }
        for _ in 0..num_planes {
            for &len in &piece_lens {
                if flusher.push(&body[pos..pos + len], penalty) {
                    cuts.push(pos);
                }
                pos += len;
            }
        }
    }
    cuts.push(pos);
    cuts
}

thread_local! {
    /// Reusable per-thread zstd compression context, avoiding repeated workspace allocations
    /// across frames (matching `python-zstandard`'s compressor reuse).
    static CCTX: std::cell::RefCell<CCtx<'static>> = std::cell::RefCell::new(CCtx::create());
}

/// Converts a libzstd error code into its human-readable error message.
fn zstd_error(code: usize) -> String {
    zstd_safe::get_error_name(code).to_string()
}

/// Streaming zstd frame builder that prepends an uncompressed block-group header.
struct FrameWriter<'a> {
    /// Borrowed thread-local zstd compression context.
    cctx: &'a mut CCtx<'static>,
    /// Output buffer holding the header followed by compressed zstd bytes.
    out: Vec<u8>,
}

impl<'a> FrameWriter<'a> {
    /// Initializes a zstd frame for a `body_len`-byte payload at `level` with `header` prepended.
    ///
    /// Pre-allocates output capacity for the worst-case compressed size plus up to `num_cuts + 1`
    /// flushed zstd blocks. Returns `Err` if libzstd rejects any session parameter.
    fn new(
        cctx: &'a mut CCtx<'static>,
        header: &[u8],
        body_len: usize,
        level: i32,
        num_cuts: usize,
    ) -> Result<Self, String> {
        // Reset session state (retaining allocated tables), configure deterministic framing flags
        // (no checksum, explicit content size), and pre-size the output buffer.
        cctx.reset(zstd_safe::ResetDirective::SessionOnly)
            .map_err(zstd_error)?;
        cctx.set_parameter(CParameter::CompressionLevel(level))
            .map_err(zstd_error)?;
        cctx.set_parameter(CParameter::ChecksumFlag(false))
            .map_err(zstd_error)?;
        cctx.set_parameter(CParameter::ContentSizeFlag(true))
            .map_err(zstd_error)?;
        cctx.set_pledged_src_size(Some(body_len as u64))
            .map_err(zstd_error)?;
        // `compress_bound` covers a single unsplit frame; add 64 bytes per flush boundary for
        // extra block headers.
        let capacity = header.len() + zstd_safe::compress_bound(body_len) + 64 * (num_cuts + 2);
        let mut out = Vec::with_capacity(capacity);
        out.extend_from_slice(header);
        Ok(FrameWriter { cctx, out })
    }

    /// Feeds `input` into the zstd stream and finishes the block (`ZSTD_e_flush`) or frame
    /// (`ZSTD_e_end`).
    ///
    /// Returns the total output length written so far, including the leading header.
    fn write(&mut self, input: &[u8], directive: ZSTD_EndDirective) -> Result<usize, String> {
        // Loop until libzstd has consumed all input bytes and flushed all internal buffered output.
        let mut input_buffer = InBuffer::around(input);
        loop {
            // Pre-allocated capacity handles the worst case; reserve more only as a safety guard
            // against a stalled loop.
            if self.out.len() == self.out.capacity() {
                self.out.reserve(1 << 16);
            }
            let position = self.out.len();
            let remaining = self
                .cctx
                .compress_stream2(
                    &mut OutBuffer::around_pos(&mut self.out, position),
                    &mut input_buffer,
                    directive,
                )
                .map_err(zstd_error)?;
            if input_buffer.pos == input.len() && remaining == 0 {
                return Ok(self.out.len());
            }
        }
    }
}

/// Compresses `body` at zstd `level` with `header` prepended, flushing zstd blocks at `cuts`.
///
/// When `max_len` is `Some(limit)`, aborts early and returns `Ok(None)` as soon as the bytes
/// flushed so far exceed `limit` (since subsequent blocks can only grow the output). With no
/// `cuts`, emits a single `ZSTD_e_end` call matching `python-zstandard`'s one-shot `compress`.
#[cfg(test)]
fn compress_with_header(
    header: &[u8],
    body: &[u8],
    cuts: &[usize],
    level: i32,
    max_len: Option<usize>,
) -> Result<Option<Vec<u8>>, String> {
    compress_frame(header, &[], body, cuts, level, max_len)
}

/// Like `compress_with_header`, with an optional `prefix` (a series table) written ahead of `body`
/// in the same zstd frame and always followed by a block flush. `cuts` are offsets into `body`.
fn compress_frame(
    header: &[u8],
    prefix: &[u8],
    body: &[u8],
    cuts: &[usize],
    level: i32,
    max_len: Option<usize>,
) -> Result<Option<Vec<u8>>, String> {
    // Borrow the thread-local CCtx, flush any series-table prefix and each non-empty interior
    // slice between consecutive cuts (checking `max_len` after every flush), and finalize the tail
    // with `ZSTD_e_end`.
    CCTX.with(|cell| {
        let mut cctx = cell.borrow_mut();
        let mut writer = FrameWriter::new(
            &mut cctx,
            header,
            prefix.len() + body.len(),
            level,
            cuts.len() + usize::from(!prefix.is_empty()),
        )?;
        if !prefix.is_empty() {
            let written = writer.write(prefix, ZSTD_e_flush)?;
            if max_len.is_some_and(|limit| written > limit) {
                return Ok(None);
            }
        }
        let mut previous_cut = 0;
        for &cut in cuts {
            if previous_cut < cut && cut < body.len() {
                let written = writer.write(&body[previous_cut..cut], ZSTD_e_flush)?;
                previous_cut = cut;
                if max_len.is_some_and(|limit| written > limit) {
                    return Ok(None);
                }
            }
        }
        writer.write(&body[previous_cut..], ZSTD_e_end)?;
        Ok(Some(writer.out))
    })
}

/// Like `select_smallest_group`, but starts with an existing `seed` best group (e.g., from a
/// per-series candidate) so uniform candidates abort early whenever they cannot beat `seed`.
fn select_smallest_group_seeded(
    shape: &GroupShape,
    candidates: &[(bool, &[u8])],
    flush: bool,
    levels: &[i32],
    seed: Option<Vec<u8>>,
) -> Result<Vec<u8>, String> {
    // 1. Precompute each candidate's header, optional serialized series table, and density cuts.
    // 2. Sweep levels in the outer loop and layouts in the inner loop so fast, low-level frames
    //    establish tight `max_len` early-abort bounds before slower levels run.
    // 3. Assign each `(layout, level)` pair a deterministic tie-break rank (byte planes first,
    //    then level index; a `seed` starts at rank `usize::MAX` so any strictly smaller candidate
    //    wins while ties keep `seed`).
    let prepared: Vec<_> = candidates
        .iter()
        .map(|&(byte_planes, body)| {
            let cuts = if flush {
                flush_points(body, shape, byte_planes)
            } else {
                vec![]
            };
            let prefix = shape.series.as_ref().map_or_else(Vec::new, |table| {
                let uniform = vec![byte_planes; table.tags.len()];
                table.to_bytes_with_layouts(&uniform)
            });
            (byte_planes, body, shape.header(byte_planes), prefix, cuts)
        })
        .collect();

    // Tracks `(best_group_bytes, best_rank)`.
    let mut best: Option<(Vec<u8>, usize)> = seed.map(|g| (g, 0));
    let rank_offset = usize::from(best.is_some());
    for (level_idx, &level) in levels.iter().enumerate() {
        for (byte_planes, body, header, prefix, cuts) in &prepared {
            let rank = rank_offset
                + if *byte_planes {
                    level_idx
                } else {
                    levels.len() + level_idx
                };
            // Allow a tie only if this candidate has a strictly better (smaller) tie-break rank.
            let max_len = best.as_ref().map(|(group, best_rank)| {
                if rank < *best_rank {
                    group.len()
                } else {
                    group.len() - 1
                }
            });
            if let Some(group) = compress_frame(header, prefix, body, cuts, level, max_len)? {
                if max_len.is_none_or(|limit| group.len() <= limit) {
                    best = Some((group, rank));
                }
            }
        }
    }
    best.map(|(group, _)| group)
        .ok_or_else(|| "no zstd levels".to_string())
}

/// Compresses each `(byte_planes, body)` uniform candidate across all zstd `levels` and returns
/// the smallest resulting block group (header + zstd frame).
///
/// Ties are broken deterministically regardless of candidate order: byte planes beat bit planes,
/// and among equal layouts the earlier level in `levels` wins. Returns `Err` if `levels` is empty
/// or libzstd fails.
fn select_smallest_group(
    shape: &GroupShape,
    candidates: &[(bool, &[u8])],
    flush: bool,
    levels: &[i32],
) -> Result<Vec<u8>, String> {
    select_smallest_group_seeded(shape, candidates, flush, levels, None)
}

/// Evaluates one series' residual slice `[a, b)` under the 1% wide-residual rule (`use_trial ==
/// false`) or a zstd level-1 trial with `TRIAL_MIN_PLANE_BYTES` fallback (`use_trial == true`).
///
/// Returns `true` for 2 byte planes, `false` for 16 bit planes.
fn choose_series_layout(
    low_plane: &[u8],
    high_plane: &[u8],
    a: usize,
    b: usize,
    use_trial: bool,
    trial_buf: &mut Vec<u8>,
) -> Result<bool, String> {
    let n = b - a;
    if n == 0 {
        return Ok(true);
    }
    let lo = &low_plane[SAMPLES_PER_PLANE_BYTE * a..SAMPLES_PER_PLANE_BYTE * b];
    let hi = &high_plane[SAMPLES_PER_PLANE_BYTE * a..SAMPLES_PER_PLANE_BYTE * b];
    let (wide, all_zero) = wide_residual_slice(lo, hi, BYTE_PLANES_BIT);
    if all_zero {
        return Ok(true);
    }
    let rule_prefers_byte =
        (wide as f64) < BYTE_PLANES_MAX_SHARE * (SAMPLES_PER_PLANE_BYTE * n) as f64;
    if !use_trial || n < TRIAL_MIN_PLANE_BYTES {
        return Ok(rule_prefers_byte);
    }

    // Run the rule's predicted winner first so it sets a tight `max_len` early-abort bound for the
    // runner-up. Ties favor byte planes.
    let order = if rule_prefers_byte {
        [true, false]
    } else {
        [false, true]
    };
    let mut best_len: Option<usize> = None;
    let mut best_is_byte = true;
    let mut cuts = Vec::with_capacity(BIT_PLANES);
    for is_byte in order {
        trial_buf.clear();
        let (num_planes, plane_len) = if is_byte {
            trial_buf.extend_from_slice(lo);
            trial_buf.extend_from_slice(hi);
            (2, SAMPLES_PER_PLANE_BYTE * n)
        } else {
            trial_buf.resize(RESIDUAL_BYTES_PER_PLANE_BYTE * n, 0);
            planes::pack_bit_planes(lo, hi, trial_buf, n, true);
            (BIT_PLANES, n)
        };
        cuts.clear();
        if plane_len >= FLUSH_MIN_PLANE_BYTES {
            for plane_idx in 0..num_planes {
                let p_start = plane_idx * plane_len;
                let p_end = p_start + plane_len;
                if is_dense_plane(&trial_buf[p_start..p_end]) {
                    cuts.push(p_end);
                }
            }
        }
        let max_len = best_len.map(|limit| if is_byte { limit } else { limit - 1 });
        if let Some(frame) = compress_frame(&[], &[], trial_buf, &cuts, TRIAL_ZSTD_LEVEL, max_len)?
        {
            if max_len.is_none_or(|limit| frame.len() <= limit) {
                best_len = Some(frame.len());
                best_is_byte = is_byte;
            }
        }
    }
    Ok(best_is_byte)
}

/// Packs a multi-series tagged group with per-series residual layouts and either density or
/// order-0 entropy zstd block flushing, keeping the smallest frame across `levels`.
fn pack_per_series(
    shape: &GroupShape,
    byte_body: &[u8],
    use_trial: bool,
    use_entropy_flush: bool,
    flush: bool,
    levels: &[i32],
) -> Result<Vec<u8>, String> {
    let table = shape
        .series
        .as_ref()
        .ok_or_else(|| "per-series packing requires a tagged group".to_string())?;
    let total_p = shape.num_plane_bytes;
    let res_start = shape.residual_start();
    let res_end = res_start + RESIDUAL_BYTES_PER_PLANE_BYTE * total_p;
    let (low_plane, high_plane) =
        byte_body[res_start..res_end].split_at(SAMPLES_PER_PLANE_BYTE * total_p);

    let series_bounds = shape.series_plane_bounds();
    let mut trial_buf = Vec::new();
    let mut series_byte_planes = Vec::with_capacity(series_bounds.len());
    for &(a, b) in &series_bounds {
        series_byte_planes.push(choose_series_layout(
            low_plane,
            high_plane,
            a,
            b,
            use_trial,
            &mut trial_buf,
        )?);
    }

    let (arranged_body, p_byte, p_bit) = pack_mixed_residuals(
        byte_body,
        res_start,
        total_p,
        &series_bounds,
        &series_byte_planes,
    );
    let cuts = if !flush {
        vec![]
    } else if use_entropy_flush {
        entropy_flush_points_mixed(
            &arranged_body,
            res_start,
            &series_bounds,
            &series_byte_planes,
            p_byte,
            p_bit,
            ENTROPY_FLUSH_PENALTY_BYTES,
        )
    } else {
        density_flush_points_mixed(
            &arranged_body,
            res_start,
            &series_bounds,
            &series_byte_planes,
            p_byte,
            p_bit,
        )
    };

    let header = shape.header(false);
    let prefix = table.to_bytes_with_layouts(&series_byte_planes);
    let mut best: Option<Vec<u8>> = None;
    for &level in levels {
        let max_len = best.as_ref().map(|g| g.len() - 1);
        if let Some(group) =
            compress_frame(&header, &prefix, &arranged_body, &cuts, level, max_len)?
        {
            if max_len.is_none_or(|limit| group.len() <= limit) {
                best = Some(group);
            }
        }
    }
    best.ok_or_else(|| "no zstd levels".to_string())
}

/// Packs and compresses an uncompressed byte-plane body into a complete block group (header +
/// zstd frame) according to `layout`, `flush`, and `levels`.
///
/// Derives the bit-plane or mixed-plane body on demand when needed. Returns `Err` if `byte_body`
/// is shorter than the residual section implied by `shape`, if `levels` is empty, or if libzstd
/// fails.
pub fn pack(
    shape: &GroupShape,
    byte_body: &[u8],
    layout: ResidualLayout,
    flush: bool,
    levels: &[i32],
) -> Result<Vec<u8>, String> {
    let (num_blocks, num_plane_bytes, has_time) =
        (shape.num_blocks, shape.num_plane_bytes, shape.has_time());
    if byte_body.len() < shape.residual_start() + BIT_PLANES * num_plane_bytes {
        return Err("body too short for its residual planes".to_string());
    }
    let multi_series = shape.num_series >= 2;
    let predict_byte_planes = || {
        wide_residual_fraction(
            byte_body,
            num_blocks,
            num_plane_bytes,
            has_time,
            BYTE_PLANES_BIT,
        ) < BYTE_PLANES_MAX_SHARE
    };
    let build_bit_body = || to_bit_planes(byte_body, num_blocks, num_plane_bytes, has_time);

    match layout {
        ResidualLayout::Heuristic if multi_series => {
            pack_per_series(shape, byte_body, false, false, flush, levels)
        }
        ResidualLayout::Heuristic if predict_byte_planes() => {
            select_smallest_group(shape, &[(true, byte_body)], flush, levels)
        }
        ResidualLayout::Heuristic => {
            select_smallest_group(shape, &[(false, &build_bit_body())], flush, levels)
        }
        ResidualLayout::PerSeries if multi_series => {
            pack_per_series(shape, byte_body, true, true, flush, levels)
        }
        ResidualLayout::BestPerSeries if multi_series => {
            let mixed = pack_per_series(shape, byte_body, true, true, flush, levels)?;
            let bit_body = build_bit_body();
            let (byte_cand, bit_cand) = ((true, byte_body), (false, bit_body.as_slice()));
            let candidates = if flush && !predict_byte_planes() {
                [bit_cand, byte_cand]
            } else {
                [byte_cand, bit_cand]
            };
            select_smallest_group_seeded(shape, &candidates, flush, levels, Some(mixed))
        }
        ResidualLayout::Best | ResidualLayout::PerSeries | ResidualLayout::BestPerSeries => {
            let bit_body = build_bit_body();
            let (byte_cand, bit_cand) = ((true, byte_body), (false, bit_body.as_slice()));
            // With flushes enabled, try the heuristic's predicted winner first so it sets a tight
            // early-abort bound; without flushes no early abort is possible, so skip the scan.
            let candidates = if flush && !predict_byte_planes() {
                [bit_cand, byte_cand]
            } else {
                [byte_cand, bit_cand]
            };
            select_smallest_group(shape, &candidates, flush, levels)
        }
    }
}

/// Serializes validated columnar block data (without a time axis) into a compressed block group.
pub fn compress_group(
    columns: &BlockColumns,
    layout: ResidualLayout,
    flush: bool,
    levels: &[i32],
) -> Result<Vec<u8>, String> {
    pack(&columns.shape, &write_body(columns), layout, flush, levels)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bitpacking::to_bit_planes;
    use crate::encoder::{encode_value_columns, EncodeParams};
    use crate::format::{parse_header, HEADER_BYTES};
    use crate::grids::{GRIDS_RATIONAL, NO_FLOOR_EXP};

    fn make_byte_body(samples: &[f64], sizes: &[i64]) -> (GroupShape, Vec<u8>) {
        let params = EncodeParams {
            min_bits: 1,
            max_bits: 16,
            orders_mask: 0b1111,
            noise_factor: 0.0,
            target_bits: 0.0,
            grids: GRIDS_RATIONAL,
            tolerance_exp: NO_FLOOR_EXP,
            tol_step: 0.0,
        };
        let enc = encode_value_columns(samples, sizes, &[], &[], &params).unwrap();
        let cols = BlockColumns::new(
            &enc.block_flags,
            &enc.block_sizes,
            &enc.grid_exponents,
            &enc.grid_scales,
            &enc.block_anchors,
            &enc.residuals,
            &enc.sample_codes,
            &enc.escaped_values,
        )
        .unwrap();
        let body = write_body(&cols);
        (cols.shape, body)
    }

    #[test]
    fn flush_points_placement_and_skips_sparse_planes() {
        // 10,000 samples -> 1,250 plane bytes (>= FLUSH_MIN_PLANE_BYTES = 1024 for bit planes).
        let sine: Vec<f64> = (0..10_000)
            .map(|i| 100.0 * (i as f64 * 0.07).sin())
            .collect();
        let (shape, byte_body) = make_byte_body(&sine, &[2500, 2500, 2500, 2500]);
        let bit_body = to_bit_planes(
            &byte_body,
            shape.num_blocks,
            shape.num_plane_bytes,
            shape.has_time(),
        );
        let start = shape.residual_start();

        for (byte_planes, body) in [(true, &byte_body), (false, &bit_body)] {
            let cuts = flush_points(body, &shape, byte_planes);
            assert!(!cuts.is_empty());
            assert_eq!(cuts[0], start);
            assert!(cuts.windows(2).all(|w| w[0] < w[1]));
            assert!(*cuts.last().unwrap() <= body.len());
            assert!(cuts.len() <= if byte_planes { 3 } else { 17 });
            let plane_bytes = if byte_planes {
                SAMPLES_PER_PLANE_BYTE * shape.num_plane_bytes
            } else {
                shape.num_plane_bytes
            };
            for &cut in &cuts[1..] {
                assert_eq!((cut - start) % plane_bytes, 0);
                let nz = body[cut - plane_bytes..cut]
                    .iter()
                    .filter(|&&b| b != 0)
                    .count();
                assert!(nz * FLUSH_MIN_DENSITY > plane_bytes);
            }
        }

        // Linear ramp has near-zero residuals -> skips empty high bit planes.
        let linear: Vec<f64> = (0..10_000).map(|i| i as f64 * 0.25).collect();
        let (lin_shape, lin_byte) = make_byte_body(&linear, &[2500, 2500, 2500, 2500]);
        let lin_bit = to_bit_planes(
            &lin_byte,
            lin_shape.num_blocks,
            lin_shape.num_plane_bytes,
            lin_shape.has_time(),
        );
        let lin_cuts = flush_points(&lin_bit, &lin_shape, false);
        assert!(
            lin_cuts.len() < 17,
            "expected empty planes skipped, got {lin_cuts:?}"
        );

        // Planes shorter than FLUSH_MIN_PLANE_BYTES skip plane flushes entirely.
        let tiny: Vec<f64> = (0..64).map(|i| i as f64).collect();
        let (tiny_shape, tiny_byte) = make_byte_body(&tiny, &[64]);
        let tiny_bit = to_bit_planes(
            &tiny_byte,
            tiny_shape.num_blocks,
            tiny_shape.num_plane_bytes,
            tiny_shape.has_time(),
        );
        assert!(flush_points(&tiny_byte, &tiny_shape, true).is_empty());
        assert!(flush_points(&tiny_bit, &tiny_shape, false).is_empty());
    }

    #[test]
    fn compress_with_header_cuts_and_max_len_abort() {
        let mut state = 12345u64;
        let mut next_byte = || {
            state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = state;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            (z >> 24) as u8
        };
        let header = [1u8, 0, 0, 0, 0, 0, 0, 0];

        // Arbitrary cut positions roundtrip with exact content size.
        let body: Vec<u8> = (0..5000).map(|_| next_byte() & 3).collect();
        for cuts in [
            &[][..],
            &[0][..],
            &[5000][..],
            &[10, 4000][..],
            &[1, 2, 3, 4999][..],
        ] {
            let group = compress_with_header(&header, &body, cuts, 3, None)
                .unwrap()
                .unwrap();
            assert_eq!(&group[..HEADER_BYTES], &header);
            let frame = &group[HEADER_BYTES..];
            assert_eq!(
                zstd_safe::get_frame_content_size(frame).unwrap(),
                Some(5000)
            );
            let mut decompressed = vec![0u8; 5000];
            let n = zstd_safe::decompress(&mut decompressed, frame).unwrap();
            assert_eq!(n, 5000);
            assert_eq!(decompressed, body);
        }

        // Incompressible 20 KiB body with flush cuts aborts early when max_len is below first block.
        let incompressible: Vec<u8> = (0..20_000).map(|_| next_byte()).collect();
        let cuts = [5000, 10_000, 15_000];
        let full = compress_with_header(&header, &incompressible, &cuts, 3, None)
            .unwrap()
            .unwrap();
        let exact_limit =
            compress_with_header(&header, &incompressible, &cuts, 3, Some(full.len())).unwrap();
        assert_eq!(exact_limit, Some(full));
        let aborted = compress_with_header(&header, &incompressible, &cuts, 3, Some(4000)).unwrap();
        assert!(aborted.is_none());
    }

    #[test]
    fn layout_tie_breaking_prefers_byte_planes() {
        let samples = vec![7.0f64; 64];
        let (shape, byte_body) = make_byte_body(&samples, &[64]);
        let bit_body = to_bit_planes(
            &byte_body,
            shape.num_blocks,
            shape.num_plane_bytes,
            shape.has_time(),
        );
        // Constant block -> all residual bytes are 0 in both layouts, so compressed sizes tie.
        // Pass bit_body BEFORE byte_body to verify tie-breaking is order-independent.
        let group = select_smallest_group(
            &shape,
            &[(false, bit_body.as_slice()), (true, byte_body.as_slice())],
            false,
            &[3],
        )
        .unwrap();
        let hdr = parse_header(&group).unwrap();
        assert!(hdr.byte_planes, "byte planes must beat bit planes on ties");
    }

    #[test]
    fn entropy_flusher_splits_on_distribution_shift() {
        let mut flusher = EntropyFlusher::new();
        // Two identical all-zero runs should never split.
        let zeros = vec![0u8; 2048];
        assert!(!flusher.push(&zeros, ENTROPY_FLUSH_PENALTY_BYTES));
        assert!(!flusher.push(&zeros, ENTROPY_FLUSH_PENALTY_BYTES));

        // A uniform 256-symbol run following zeros has completely different order-0 statistics
        // and easily clears the 64-byte penalty.
        let uniform: Vec<u8> = (0..2048).map(|i| (i & 0xFF) as u8).collect();
        assert!(flusher.push(&uniform, ENTROPY_FLUSH_PENALTY_BYTES));
        // Another identical uniform run merges into the restarted run.
        assert!(!flusher.push(&uniform, ENTROPY_FLUSH_PENALTY_BYTES));
    }

    #[test]
    fn residual_layout_parse_roundtrip() {
        for layout in [
            ResidualLayout::Heuristic,
            ResidualLayout::Best,
            ResidualLayout::PerSeries,
            ResidualLayout::BestPerSeries,
        ] {
            assert_eq!(ResidualLayout::parse(layout.as_str()).unwrap(), layout);
        }
        assert!(ResidualLayout::parse("unknown").is_err());
    }
}
