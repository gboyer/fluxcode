// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Garry Boyer
//! Compression policy: residual layout selection, density-based zstd block flushing, and
//! early-aborted candidate framing.

use crate::bitpacking::{to_bit_planes, wide_residual_fraction, write_body};
use crate::format::{BlockColumns, GroupShape, BIT_PLANES, SAMPLES_PER_PLANE_BYTE};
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
/// Maximum fraction of wide residuals for which the heuristic chooses byte planes over bit planes
/// in a single-series group.
pub const BYTE_PLANES_MAX_SHARE: f64 = 0.01;
/// Maximum fraction of wide residuals for which the heuristic chooses byte planes over bit planes
/// in a multi-series tagged group (where series are grouped by shape and separated by flushes, so
/// byte planes keep winning until a large share of samples are wide).
pub const TAGGED_BYTE_PLANES_MAX_SHARE: f64 = 0.35;

/// Chunk size (in bytes) for inner non-zero-byte summation when measuring plane density.
/// Keeping each inner sum bounded by 4096 allows auto-vectorization in `u32` lanes without overflow.
const DENSITY_CHUNK_BYTES: usize = 4096;

/// Policy controlling which residual layout(s) to compress.
#[derive(Clone, Copy)]
pub enum ResidualLayout {
    /// Choose byte planes when fewer than `BYTE_PLANES_MAX_SHARE` of residuals reach
    /// `2^BYTE_PLANES_BIT`, otherwise choose bit planes (one layout compressed).
    Heuristic,
    /// Compress both byte-plane and bit-plane layouts and keep the smaller frame.
    Best,
}

impl ResidualLayout {
    /// Parses a layout policy name (`"heuristic"` or `"best"`), returning `Err` for unknown names.
    pub fn parse(name: &str) -> Result<Self, String> {
        match name {
            "heuristic" => Ok(ResidualLayout::Heuristic),
            "best" => Ok(ResidualLayout::Best),
            _ => Err(format!("unknown layout {name:?}")),
        }
    }
}

/// Computes byte offsets in `body` where zstd blocks should be flushed.
///
/// Returns an empty vector when `shape.num_plane_bytes == 0` or when a single residual plane is
/// shorter than `FLUSH_MIN_PLANE_BYTES`. Otherwise places a flush right after the metadata/time
/// prefix, flushes at series boundaries inside each residual plane when both sides are at least
/// `SERIES_FLUSH_MIN_BYTES`, and flushes after every residual plane whose non-zero byte density
/// exceeds `1 / FLUSH_MIN_DENSITY`.
fn flush_points(body: &[u8], shape: &GroupShape, byte_planes: bool) -> Vec<usize> {
    // Flushing after metadata and after each dense residual plane lets zstd build separate
    // Huffman/FSE tables for planes with distinct symbol distributions while coalescing sparse
    // high-order planes into a single block.
    let num_plane_bytes = shape.num_plane_bytes;
    if num_plane_bytes == 0 {
        return vec![];
    }
    let start = shape.residual_start();
    let (plane_bytes, num_planes) = if byte_planes {
        (SAMPLES_PER_PLANE_BYTE * num_plane_bytes, 2)
    } else {
        (num_plane_bytes, BIT_PLANES)
    };
    if plane_bytes < FLUSH_MIN_PLANE_BYTES {
        return vec![];
    }
    let mut points = vec![start];
    let unit = if byte_planes {
        SAMPLES_PER_PLANE_BYTE
    } else {
        1
    };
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
        // Sum non-zero bytes in 4096-byte chunks so LLVM auto-vectorizes the inner loop in u32
        // lanes without widening every byte to usize.
        let nonzero_bytes = body[plane_start..plane_end]
            .chunks(DENSITY_CHUNK_BYTES)
            .map(|chunk| chunk.iter().map(|&byte| (byte != 0) as u32).sum::<u32>() as usize)
            .sum::<usize>();
        if nonzero_bytes * FLUSH_MIN_DENSITY > plane_bytes {
            points.push(plane_end);
        }
    }
    points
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

/// Compresses each `(byte_planes, body)` candidate across all zstd `levels` and returns the
/// smallest resulting block group (header + zstd frame).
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
    // 1. Precompute each candidate's 8-byte header and optional density-based flush cuts.
    // 2. Sweep levels in the outer loop and layouts in the inner loop so fast, low-level frames
    //    establish tight `max_len` early-abort bounds before slower levels run.
    // 3. Assign each `(layout, level)` pair a deterministic tie-break rank (byte planes first,
    //    then level index) so equal-size frames choose the same winner regardless of evaluation order.
    let prepared: Vec<_> = candidates
        .iter()
        .map(|&(byte_planes, body)| {
            let cuts = if flush {
                flush_points(body, shape, byte_planes)
            } else {
                vec![]
            };
            (byte_planes, body, shape.header(byte_planes), cuts)
        })
        .collect();

    // Tracks `(best_group_bytes, best_rank)`.
    let mut best: Option<(Vec<u8>, usize)> = None;
    for (level_idx, &level) in levels.iter().enumerate() {
        for (byte_planes, body, header, cuts) in &prepared {
            let rank = if *byte_planes {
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
            if let Some(group) =
                compress_frame(header, &shape.series_table, body, cuts, level, max_len)?
            {
                if max_len.is_none_or(|limit| group.len() <= limit) {
                    best = Some((group, rank));
                }
            }
        }
    }
    best.map(|(group, _)| group)
        .ok_or_else(|| "no zstd levels".to_string())
}

/// Packs and compresses an uncompressed byte-plane body into a complete block group (header +
/// zstd frame) according to `layout`, `flush`, and `levels`.
///
/// Derives the bit-plane body on demand when needed. Returns `Err` if `byte_body` is shorter than
/// the residual section implied by `shape`, if `levels` is empty, or if libzstd fails.
pub fn pack(
    shape: &GroupShape,
    byte_body: &[u8],
    layout: ResidualLayout,
    flush: bool,
    levels: &[i32],
) -> Result<Vec<u8>, String> {
    // Validate that `byte_body` covers the residual planes, then dispatch to either the heuristic
    // (compress one layout) or exhaustive `Best` mode (compress both, ordering the heuristic's
    // favorite first when flushing so the runner-up can abort early).
    let (num_blocks, num_plane_bytes, has_time) =
        (shape.num_blocks, shape.num_plane_bytes, shape.has_time());
    if byte_body.len() < shape.residual_start() + BIT_PLANES * num_plane_bytes {
        return Err("body too short for its residual planes".to_string());
    }
    let max_share = if shape.num_series > 1 {
        TAGGED_BYTE_PLANES_MAX_SHARE
    } else {
        BYTE_PLANES_MAX_SHARE
    };
    let predict_byte_planes = || {
        wide_residual_fraction(
            byte_body,
            num_blocks,
            num_plane_bytes,
            has_time,
            BYTE_PLANES_BIT,
        ) < max_share
    };
    let build_bit_body = || to_bit_planes(byte_body, num_blocks, num_plane_bytes, has_time);

    match layout {
        ResidualLayout::Heuristic if predict_byte_planes() => {
            select_smallest_group(shape, &[(true, byte_body)], flush, levels)
        }
        ResidualLayout::Heuristic => {
            select_smallest_group(shape, &[(false, &build_bit_body())], flush, levels)
        }
        ResidualLayout::Best => {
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
}
