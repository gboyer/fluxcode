# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Garry Boyer
"""End-to-end demo: Edge multi-series transit -> Cloud demux/compaction -> SQLite storage.

Demonstrates:
  1. Edge producer uploading small (5 s) multi-series ``encode_tagged`` packets across
     heterogeneous tags (100 Hz vibration, 1 Hz temperature/pressure with jitter, sparse
     deadband events) using automatic ``TimeBlockSizing``.
  2. Lossless ingest demux via ``split_tagged`` and fast-path lossless compaction via
     ``concat`` (zero decode / zero re-quantization).
  3. Out-of-order, multi-row, shifted-timestamp backfill via decode-then-upsert:
     decode incoming delta -> compute ``contiguous_ranges`` deadband -> partition into
     strict ``[row_start, row_end)`` storage rows -> per-row ``upsert`` (carrying
     untouched blocks over losslessly) -> SQLite storage.

Run:
    uv run python experimental/cloud_demo.py
"""

from __future__ import annotations

import argparse
import sqlite3
import time
from collections import defaultdict

import numpy as np

import signewton.codec
from signewton.codec import Params, SeriesInput, TimeBlockSizing

T0 = np.datetime64("2026-06-01T00:00:00", "ms")
MS = np.timedelta64(1, "ms")
SEC = np.timedelta64(1, "s")


# ======================================================================================
# 1. Edge Producer: 5-second multi-series transit packets
# ======================================================================================


def generate_plant_data(duration_s: int, seed: int = 42) -> dict[str, tuple[np.ndarray, np.ndarray, float]]:
    """Generates heterogeneous plant telemetry: tag -> (values, times_ms, abs_tol)."""
    rng = np.random.default_rng(seed)

    # 1 Hz exact decimal temperature (0.01 °C)
    t_ti = T0 + np.arange(duration_s, dtype=np.int64) * 1000 * MS
    x_ti = np.round(65.0 + 3.0 * np.sin(np.arange(duration_s) / 180.0) + rng.normal(0, 0.02, duration_s), 2)

    # 1 Hz noisy pressure with ±15 ms clock jitter and 0.2 kPa physical tolerance
    jitter = rng.integers(-15, 16, size=duration_s, dtype=np.int64)
    jitter[0] = 0
    t_pi = T0 + np.maximum.accumulate(np.arange(duration_s, dtype=np.int64) * 1000 + jitter) * MS
    x_pi = 500.0 + 25.0 * np.cos(np.arange(duration_s) / 120.0) + rng.normal(0, 0.3, duration_s)

    # 100 Hz vibration waveform
    n_vib = duration_s * 100
    t_vib = T0 + np.arange(n_vib, dtype=np.int64) * 10 * MS
    tt = np.arange(n_vib) * 0.01
    x_vib = 0.8 * np.sin(2 * np.pi * 17.5 * tt) + 0.3 * np.sin(2 * np.pi * 43.0 * tt) + rng.normal(0, 0.05, n_vib)

    # Sparse deadband / event tag (~1 event every 25 s on average)
    n_ev = max(1, duration_s // 25)
    ev_ms = np.sort(rng.choice(duration_s * 1000, size=n_ev, replace=False)).astype(np.int64)
    t_ev = T0 + ev_ms * MS
    x_ev = rng.choice([0.0, 1.0, 2.0, 3.0], size=n_ev)

    return {
        "PLANT1.U1.TI-101.PV": (x_ti, t_ti, 0.0),
        "PLANT1.U1.PI-202.PV": (x_pi, t_pi, 0.2),
        "PLANT1.U1.VIB-301.PV": (x_vib, t_vib, 0.0),
        "PLANT1.U1.ALM-401.PV": (x_ev, t_ev, 0.0),
    }


def make_edge_packets(
    plant: dict[str, tuple[np.ndarray, np.ndarray, float]],
    duration_s: int,
    interval_s: int,
    params: Params,
) -> list[bytes]:
    """Chunks the plant data into small multi-series transit packets (every ``interval_s``)."""
    packets: list[bytes] = []
    for start_s in range(0, duration_s, interval_s):
        lo = T0 + start_s * SEC
        hi = T0 + min(duration_s, start_s + interval_s) * SEC
        batch: dict[str, SeriesInput] = {}
        for tag, (vals, times, tol) in plant.items():
            i0 = int(np.searchsorted(times, lo, side="left"))
            i1 = int(np.searchsorted(times, hi, side="left"))
            batch[tag] = SeriesInput(vals[i0:i1], times[i0:i1], absolute_tolerance=tol)
        packets.append(signewton.codec.encode_tagged(batch, params, effort=2).payload)
    return packets


# ======================================================================================
# 2. Cloud Storage (SQLite) & Compaction Engine
# ======================================================================================


class CloudStore:
    """SQLite-backed per-tag time-partitioned store: primary key (tag, row_start_ms)."""

    def __init__(self, row_duration_s: int = 900) -> None:
        self.row_duration_ms = row_duration_s * 1000
        self.conn = sqlite3.connect(":memory:")
        self.conn.execute(
            "CREATE TABLE series_rows ("
            "  tag TEXT NOT NULL,"
            "  row_start_ms INTEGER NOT NULL,"
            "  payload BLOB NOT NULL,"
            "  PRIMARY KEY (tag, row_start_ms)"
            ")"
        )
        # In-memory staging buffer of demuxed per-tag packets before compaction.
        self.staging: dict[tuple[str, int], list[bytes]] = defaultdict(list)

    def _row_start_ms(self, t_ms: int) -> int:
        return (t_ms // self.row_duration_ms) * self.row_duration_ms

    def get_row(self, tag: str, row_start_ms: int) -> bytes | None:
        row = self.conn.execute(
            "SELECT payload FROM series_rows WHERE tag = ? AND row_start_ms = ?",
            (tag, row_start_ms),
        ).fetchone()
        return None if row is None else bytes(row[0])

    def put_row(self, tag: str, row_start_ms: int, payload: bytes) -> None:
        self.conn.execute(
            "INSERT OR REPLACE INTO series_rows (tag, row_start_ms, payload) VALUES (?, ?, ?)",
            (tag, row_start_ms, payload),
        )

    def ingest_transit_packet_lossless(self, packet: bytes, row_start_ms: int) -> dict[str, int]:
        """Fast-path ingest: lossless ``split_tagged`` into per-tag staging buffers."""
        demuxed = signewton.codec.split_tagged(packet, effort=2, keep_tag=True)
        for tag, payload in demuxed.items():
            self.staging[(tag, row_start_ms)].append(payload)
        return {tag: len(p) for tag, p in demuxed.items()}

    def compact_staged_lossless(self) -> int:
        """Compaction Path A: lossless ``concat`` of non-overlapping staged packets into SQLite."""
        total_bytes = 0
        for (tag, row_start_ms), packets in list(self.staging.items()):
            existing = self.get_row(tag, row_start_ms)
            chain = [existing, *packets] if existing is not None else packets
            merged = signewton.codec.concat(chain, effort=4)
            self.put_row(tag, row_start_ms, merged)
            total_bytes += len(merged)
            del self.staging[(tag, row_start_ms)]
        return total_bytes

    def coalesce_row(
        self,
        tag: str,
        row_start_ms: int,
        params: Params,
        abs_tol: float,
        sizing: TimeBlockSizing,
    ) -> bytes:
        """Optional seal step: coalesce many tiny transit blocks into larger epoch-aligned blocks."""
        existing = self.get_row(tag, row_start_ms)
        assert existing is not None
        dec = signewton.codec.decode_group(existing)
        assert dec.times is not None
        sizes = signewton.codec.time_block_sizes(dec.times, sizing)
        repacked = signewton.codec.encode_blocks(
            dec.values,
            sizes,
            params,
            times=dec.times,
            tag=tag,
            absolute_tolerance=abs_tol,
            effort=4,
        ).payload
        self.put_row(tag, row_start_ms, repacked)
        return repacked

    def upsert_backfill(
        self,
        backfill_packet: bytes,
        tolerances: dict[str, float],
        params: Params,
    ) -> list[tuple[str, int]]:
        """Compaction Path B: decode incoming delta -> compute contiguous_ranges before
        row partitioning -> clip ranges to each [row_start, row_end) -> per-row upsert.
        """
        touched_rows: list[tuple[str, int]] = []
        dec = signewton.codec.decode_group(backfill_packet)
        for tag, part in dec.series().items():
            assert part.times is not None
            if part.values.size == 0:
                continue
            # Compute contiguous_ranges BEFORE partitioning by storage row so a jittered
            # sample sitting right on a row boundary (e.g. 299.990s for a 300s row) is
            # still covered by the row's clipped delete_ranges.
            full_ranges = signewton.codec.contiguous_ranges(part.times).view(np.int64)
            ticks_ms = part.times.view(np.int64)
            min_row = self._row_start_ms(int(full_ranges[:, 0].min()))
            max_row = self._row_start_ms(int(full_ranges[:, 1].max() - 1))
            for row_start_ms in range(min_row, max_row + 1, self.row_duration_ms):
                row_end_ms = row_start_ms + self.row_duration_ms
                mask = (ticks_ms >= row_start_ms) & (ticks_ms < row_end_ms)
                r_vals = part.values[mask]
                r_times = part.times[mask]
                r_start = np.datetime64(row_start_ms, "ms")
                r_end = np.datetime64(row_end_ms, "ms")
                # Clip full_ranges to [row_start_ms, row_end_ms)
                clipped = []
                for r0, r1 in full_ranges.tolist():
                    c0 = max(r0, row_start_ms)
                    c1 = min(r1, row_end_ms)
                    if c0 < c1:
                        clipped.append((c0, c1))
                del_ranges = (
                    np.array(clipped, dtype=np.int64).view("datetime64[ms]")
                    if clipped
                    else None
                )
                if r_vals.size == 0 and del_ranges is None:
                    continue

                existing = self.get_row(tag, row_start_ms)
                tol = tolerances.get(tag, 0.0)
                if existing is None:
                    if r_vals.size == 0:
                        continue
                    sizes = signewton.codec.time_block_sizes(r_times)
                    updated = signewton.codec.encode_blocks(
                        r_vals, sizes, params, times=r_times, tag=tag, absolute_tolerance=tol
                    ).payload
                else:
                    updated = signewton.codec.upsert(
                        existing,
                        r_vals,
                        r_times,
                        params,
                        delete_ranges=del_ranges,
                        start_time=r_start,
                        end_time=r_end,
                        absolute_tolerance=tol,
                        effort=4,
                    ).payload
                self.put_row(tag, row_start_ms, updated)
                touched_rows.append((tag, row_start_ms))
        return touched_rows

    def query(self, tag: str, t_start: np.datetime64, t_end: np.datetime64) -> tuple[np.ndarray, np.ndarray]:
        """Queries a tag across all overlapping SQLite rows in [t_start, t_end)."""
        s_ms = int(t_start.astype("datetime64[ms]").view(np.int64))
        e_ms = int(t_end.astype("datetime64[ms]").view(np.int64))
        rows = self.conn.execute(
            "SELECT row_start_ms, payload FROM series_rows "
            "WHERE tag = ? AND row_start_ms >= ? AND row_start_ms < ? "
            "ORDER BY row_start_ms",
            (tag, self._row_start_ms(s_ms), e_ms),
        ).fetchall()
        vals_out, times_out = [], []
        for row_start_ms, payload in rows:
            dec = signewton.codec.decode_group(bytes(payload))
            assert dec.times is not None
            # Verify strict row isolation invariant
            if dec.times.size:
                t_ms = dec.times.view(np.int64)
                assert int(t_ms[0]) >= row_start_ms, f"{tag}: leaked before row_start"
                assert int(t_ms[-1]) < row_start_ms + self.row_duration_ms, f"{tag}: leaked past row_end"
            m = (dec.times >= t_start) & (dec.times < t_end)
            vals_out.append(dec.values[m])
            times_out.append(dec.times[m])
        if not vals_out:
            return np.empty(0, np.float64), np.empty(0, "datetime64[ms]")
        return np.concatenate(vals_out), np.concatenate(times_out)


# ======================================================================================
# 3. End-to-End Run & Verification
# ======================================================================================


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--duration-s", type=int, default=1800, help="Total simulated duration in seconds (default: 1800 = 30 min)")
    ap.add_argument("--interval-s", type=int, default=5, help="Edge upload interval in seconds (default: 5)")
    ap.add_argument("--row-s", type=int, default=900, help="SQLite storage row duration in seconds (default: 900 = 15 min)")
    args = ap.parse_args()
    if args.row_s % args.interval_s != 0:
        ap.error("--row-s must be a multiple of --interval-s")
    if args.duration_s < args.row_s + 30:
        ap.error("--duration-s must be at least --row-s + 30 for the cross-row backfill")

    params = Params()
    plant = generate_plant_data(args.duration_s)
    tolerances = {tag: tol for tag, (_, _, tol) in plant.items()}
    total_samples = sum(v.size for v, _, _ in plant.values())
    raw_bytes = total_samples * 16  # 8B float64 + 8B int64 timestamp

    t0 = time.perf_counter()
    packets = make_edge_packets(plant, args.duration_s, args.interval_s, params)
    edge_ms = (time.perf_counter() - t0) * 1000
    transit_bytes = sum(len(p) for p in packets)

    # Ingest + Path A lossless concat compaction
    store = CloudStore(row_duration_s=args.row_s)
    t1 = time.perf_counter()
    staged_bytes = 0
    for idx, pkt in enumerate(packets):
        pkt_start_ms = int(T0.view(np.int64)) + idx * args.interval_s * 1000
        row_key = (pkt_start_ms // store.row_duration_ms) * store.row_duration_ms
        per_tag_sizes = store.ingest_transit_packet_lossless(pkt, row_key)
        staged_bytes += sum(per_tag_sizes.values())
    concat_bytes = store.compact_staged_lossless()
    path_a_ms = (time.perf_counter() - t1) * 1000

    # Coalesce tiny 5s blocks into epoch-aligned storage blocks (~1000 samples/block)
    t2 = time.perf_counter()
    coalesced_bytes = 0
    for tag, row_start_ms in store.conn.execute("SELECT tag, row_start_ms FROM series_rows").fetchall():
        p = store.coalesce_row(tag, row_start_ms, params, tolerances[tag], TimeBlockSizing(preferred_size=1000))
        coalesced_bytes += len(p)
    coalesce_ms = (time.perf_counter() - t2) * 1000

    # Path B: Late backfill spanning across two storage rows with +18ms shifted timestamps!
    boundary_s = args.row_s
    t_backfill = T0 + (np.arange(boundary_s - 30, boundary_s + 30, dtype=np.int64) * 1000 + 18) * MS
    x_ti_fix = np.full(60, 77.77)
    x_pi_fix = np.full(60, 555.5)
    backfill_pkt = signewton.codec.encode_tagged(
        {
            "PLANT1.U1.TI-101.PV": SeriesInput(x_ti_fix, t_backfill, absolute_tolerance=0.0),
            "PLANT1.U1.PI-202.PV": SeriesInput(x_pi_fix, t_backfill, absolute_tolerance=0.2),
        },
        params,
    ).payload

    t3 = time.perf_counter()
    touched = store.upsert_backfill(backfill_pkt, tolerances, params)
    path_b_ms = (time.perf_counter() - t3) * 1000

    # Verify cross-row query, timestamp-level non-interleaving, and accuracy
    for tag, (orig_v, orig_t, tol) in plant.items():
        q_v, q_t = store.query(tag, T0, T0 + args.duration_s * SEC)
        assert q_v.size == orig_v.size, f"{tag}: expected {orig_v.size} samples, got {q_v.size}"
        if tag in ("PLANT1.U1.TI-101.PV", "PLANT1.U1.PI-202.PV"):
            # Verify the backfill window contains ONLY the new +18ms timestamps (no old interleaved ticks)
            win = (q_t >= t_backfill[0] - 500 * MS) & (q_t <= t_backfill[-1] + 500 * MS)
            np.testing.assert_array_equal(q_t[win], t_backfill)
            expected_fix = x_ti_fix if tag.endswith("TI-101.PV") else x_pi_fix
            assert np.abs(q_v[win] - expected_fix).max() <= tol + 1e-12
        else:
            assert np.abs(q_v - orig_v).max() <= 0.05

    # Exact decimal preservation outside backfill window on TI-101
    ti_v, ti_t = store.query("PLANT1.U1.TI-101.PV", T0, T0 + (boundary_s - 60) * SEC)
    np.testing.assert_array_equal(ti_v, plant["PLANT1.U1.TI-101.PV"][0][: ti_v.size])

    print(f"Edge -> Cloud SQLite Demo ({args.duration_s}s, {len(packets)}x {args.interval_s}s packets, {args.row_s}s SQLite rows)")
    print(f"  Total samples:        {total_samples:,} ({raw_bytes / 1024:.1f} KiB raw float64+int64)")
    print(f"  Edge transit packets: {transit_bytes / 1024:.1f} KiB ({8 * transit_bytes / total_samples:.2f} bits/sample) in {edge_ms:.1f} ms")
    print(f"  Demuxed staged total: {staged_bytes / 1024:.1f} KiB (lossless split_tagged)")
    print(f"  Path A concat rows:   {concat_bytes / 1024:.1f} KiB ({8 * concat_bytes / total_samples:.2f} bits/sample) in {path_a_ms:.1f} ms (zero re-quant)")
    print(f"  Coalesced rows:       {coalesced_bytes / 1024:.1f} KiB ({8 * coalesced_bytes / total_samples:.2f} bits/sample) in {coalesce_ms:.1f} ms")
    print(f"  Path B backfill:      touched {len(touched)} rows across boundary in {path_b_ms:.1f} ms (verified exact ticks & row isolation)")
    print("All invariants verified!")


if __name__ == "__main__":
    main()
