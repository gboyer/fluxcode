# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Garry Boyer
"""Tagged multi-series block groups benchmark on mixed-sensor corpora (Rust codec).

Compares, per scenario: one untagged block group per series vs one tagged group across
series orders (input, tag, shape), effort levels (1, 2, 4, 5, 9), and encode/decode speed
(including lazy ``DecodedGroup.series()`` creation, single-tag lookup, and full split).
Every scenario mixes sensor types (temperature, pressure, flow, level, valves,
setpoints, status, analyzers, motor current, speed, vibration RMS and raw vibration
waveforms), with unit-first hierarchical tags.

    uv run python bench/multiseries.py [--quick] [--out bench/MULTISERIES_results.json]
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Literal

import numpy as np
import zstandard

import signewton.codec
from signewton.codec import _compress

NS = 1_000_000_000
T0 = 1_790_035_200 * NS  # 2026-09-22 00:00 UTC
REPO = Path(__file__).resolve().parents[1]
_LOCAL_DATA = REPO / "experimental" / "public_datasets" / "data"
_HOME_DATA = Path.home() / "fluxcode" / "experimental" / "public_datasets" / "data"
DATA = Path(
    os.environ.get("SIGNEWTON_DATA_DIR")
    or os.environ.get("FLUXCODE_DATA_DIR")
    or (_LOCAL_DATA if _LOCAL_DATA.exists() else _HOME_DATA)
)


@dataclass
class Series:
    tag: str
    values: np.ndarray
    sizes: np.ndarray
    ticks: np.ndarray  # int64 ns


@dataclass
class Scenario:
    name: str
    note: str
    series: list[Series]

    @property
    def samples(self) -> int:
        return sum(s.values.shape[0] for s in self.series)


# ---------------------------------------------------------------------------
# Synthetic plant: many sensor kinds
# ---------------------------------------------------------------------------

# kind -> (ISA tag stem, weight)
KINDS = {
    "temperature": ("TI", 0.16),
    "pressure": ("PI", 0.13),
    "flow": ("FI", 0.12),
    "level": ("LI", 0.07),
    "valve": ("ZI", 0.06),
    "controller": ("TIC", 0.12),  # PV + SP + OP
    "ph": ("AI", 0.04),
    "current": ("II", 0.07),
    "speed": ("SI", 0.04),
    "status": ("XV", 0.04),
    "vibration": ("VI", 0.15),  # vibration RMS (velocity, mm/s)
}


def _lag(u: np.ndarray, alpha: float) -> np.ndarray:
    """First-order lag y[k] = y[k-1] + alpha * (u[k] - y[k-1]), from y[-1] = u[0]."""
    out = [0.0] * u.shape[0]
    y, b = float(u[0]), 1.0 - alpha
    for k, v in enumerate(u.tolist()):
        y = b * y + alpha * v
        out[k] = y
    return np.array(out)


def _ou(rng: np.random.Generator, n: int, tau: float, sigma: float) -> np.ndarray:
    return _lag(rng.normal(0, sigma * np.sqrt(2 * tau), n), 1 / tau)


def _steps(
    rng: np.random.Generator,
    n: int,
    per_hour: float,
    lo: float,
    hi: float,
    quantum: float,
) -> np.ndarray:
    k = max(0, rng.poisson(per_hour * n / 3600))
    cuts = np.sort(rng.integers(1, n, k))
    levels = np.round(rng.uniform(lo, hi, k + 1) / quantum) * quantum
    return levels[np.searchsorted(cuts, np.arange(n), side="right")]


def signal(kind: str, rng: np.random.Generator, n: int) -> list[tuple[str, np.ndarray]]:
    """1 s scans of one sensor (controller: PV, SP, OP). Returns (suffix, values)."""
    if kind == "temperature":
        x = rng.uniform(20, 300) + _ou(rng, n, 900, 1.5) + rng.normal(0, 0.03, n)
        return [("", np.round(x, 2))]
    if kind == "pressure":
        sp = _steps(rng, n, 0.3, 2, 40, 0.5)
        return [("", np.round(_lag(sp, 1 / 30) + _ou(rng, n, 5, 0.05), 3))]
    if kind == "flow":
        counts = np.clip(
            np.round(
                rng.uniform(800, 3200) + _ou(rng, n, 20, 40) + rng.normal(0, 8, n)
            ),
            0,
            4095,
        )
        return [("", counts * (500 / 4095))]  # 12-bit ADC scaled to 0..500
    if kind == "level":
        x = 50 + 30 * np.sin(2 * np.pi * np.arange(n) / rng.uniform(2000, 9000))
        return [("", np.round(x + rng.normal(0, 0.02, n), 2))]
    if kind == "valve":
        return [("", np.round(_lag(_steps(rng, n, 2, 0, 100, 5), 1 / 10), 1))]
    if kind == "controller":
        sp = _steps(rng, n, 0.5, 50, 150, 0.5)
        pv = np.round(_lag(sp, 1 / 60) + _ou(rng, n, 10, 0.4), 2)
        op = np.round(np.clip(50 + (sp - pv) * 5 + _ou(rng, n, 30, 3), 0, 100), 1)
        return [(".PV", pv), (".SP", sp), (".OP", op)]
    if kind == "ph":
        x = 7 + _ou(rng, n, 600, 0.2) + rng.normal(0, 0.004, n)
        return [("", x.astype(np.float32).astype(np.float64))]
    if kind == "current":
        x = _lag(_steps(rng, n, 1, 30, 60, 0.5), 0.1) + rng.normal(0, 1.0, n)
        return [("", np.round(x, 2))]
    if kind == "speed":
        return [("", np.round(_lag(_steps(rng, n, 0.5, 900, 1800, 10), 0.05)))]
    if kind == "status":
        return [("", (_steps(rng, n, 0.5, 0, 1, 1)).astype(np.float64))]
    # vibration RMS: positive, broadband float64 (no grid), occasional bursts
    x = rng.uniform(0.5, 4) * np.exp(_ou(rng, n, 30, 0.15)) + np.abs(
        rng.normal(0, 0.05, n)
    )
    return [("", x)]


def plant_tags(num: int, rng: np.random.Generator) -> list[tuple[str, str]]:
    """(tag base, kind) in creation order: unit-first hierarchical names."""
    kinds, weights = zip(*[(k, w) for k, (_, w) in KINDS.items()], strict=True)
    p = np.array(weights) / sum(weights)
    out, used = [], set()
    while len(out) < num:
        kind = str(rng.choice(kinds, p=p))
        stem = KINDS[kind][0]
        if kind == "controller":
            stem = str(rng.choice(["TIC", "PIC", "FIC", "LIC"]))
        unit = int(rng.integers(1, 6))
        base = f"PLANT1.U{unit}.{stem}-{unit}{rng.integers(1, 100):02d}{rng.choice(['', 'A', 'B'])}"
        if base not in used:
            used.add(base)
            out.append((base, kind))
    return out


def plant(num: int, seconds: int, block_s: int, seed: int) -> list[Series]:
    rng = np.random.default_rng(seed)
    out = []
    t = T0 + np.arange(seconds, dtype=np.int64) * NS
    for base, kind in plant_tags(num, rng):
        for suffix, x in signal(kind, rng, seconds):
            sizes = np.full(seconds // block_s, block_s, np.int64)
            out.append(Series(base + suffix, x, sizes, t))
    return out[:num] if len(out) > num else out


def deadband(x: np.ndarray, dev: float) -> np.ndarray:
    """Indices an exception (deadband) filter reports, plus first/last."""
    keep = [0]
    last = x[0]
    diff_idx = np.flatnonzero(np.abs(np.diff(x)) > 0) + 1
    for k in diff_idx:
        if abs(x[k] - last) > dev:
            keep.append(k)
            last = x[k]
    keep.append(x.shape[0] - 1)
    return np.unique(np.array(keep))


def plant_exception_day(num: int, seed: int) -> list[Series]:
    rng = np.random.default_rng(seed)
    n = 86_400
    out = []
    for base, kind in plant_tags(num, rng):
        for suffix, x in signal(kind, rng, n):
            dev = 0.5 * float(np.std(np.diff(x[:3600])) + 1e-9) * 3
            idx = deadband(x, dev)
            sizes = np.bincount(idx // 3600, minlength=24).astype(np.int64)
            out.append(
                Series(base + suffix, x[idx], sizes, T0 + idx.astype(np.int64) * NS)
            )
    return out


def sparse(num: int, seed: int) -> list[Series]:
    rng = np.random.default_rng(seed)
    out, used = [], set()
    while len(out) < num:
        unit = int(rng.integers(1, 6))
        stem = str(rng.choice(["XV", "HS", "TAH", "PAL", "TIC", "FIC"]))
        attr = {"TIC": ".SP", "FIC": ".MODE"}.get(stem, "")
        tag = f"PLANT1.U{unit}.{stem}-{unit}{rng.integers(1, 100):02d}{rng.choice(['', 'A'])}{attr}"
        if tag in used:
            continue
        used.add(tag)
        k = int(rng.poisson(6))
        idx = np.unique(
            np.concatenate([[0, 86_399], rng.integers(1, 86_399, k), [28_800, 57_600]])
        )
        if attr == ".SP":
            x = np.round(rng.uniform(20, 180, idx.shape[0]) * 2) / 2
        elif attr == ".MODE":
            x = rng.choice([1.0, 2.0, 3.0], idx.shape[0])
        else:
            x = (np.arange(idx.shape[0]) + rng.integers(2)) % 2.0
        out.append(
            Series(tag, x, np.array([idx.shape[0]]), T0 + idx.astype(np.int64) * NS)
        )
    return out


# ---------------------------------------------------------------------------
# Real data
# ---------------------------------------------------------------------------


def hydraulic(cycles: int = 10) -> list[Series]:
    """All 17 UCI hydraulic rig channels: 100 Hz pressure/power, 10 Hz flow, 1 Hz rest."""
    root = DATA / "uci" / "hydraulic_systems"
    rates = {"PS": 100, "EP": 100, "FS": 10}
    out = []
    for name in [
        "PS1",
        "PS2",
        "PS3",
        "PS4",
        "PS5",
        "PS6",
        "EPS1",
        "FS1",
        "FS2",
        "TS1",
        "TS2",
        "TS3",
        "TS4",
        "VS1",
        "CE",
        "CP",
        "SE",
    ]:
        rows = np.loadtxt(root / f"{name}.txt", max_rows=cycles)
        hz = rates.get(name[:2], 1)
        x = rows.ravel()
        t = T0 + (np.arange(x.shape[0]) * (NS // hz)).astype(np.int64)
        out.append(
            Series(f"HYD.RIG1.{name}", x, np.full(cycles, rows.shape[1], np.int64), t)
        )
    return out


def _public(loader: str) -> list:
    import importlib

    pub_dir = REPO / "experimental" / "public_datasets"
    if not pub_dir.exists():
        pub_dir = Path.home() / "signewton.codec" / "experimental" / "public_datasets"
    if str(pub_dir) not in sys.path:
        sys.path.insert(0, str(pub_dir))
    os.environ.setdefault("FLUXCODE_DATA_DIR", str(DATA))
    analyze = importlib.import_module("analyze")

    return list(getattr(analyze, loader)())


def cwru(seconds: int = 10) -> list[Series]:
    """Real bearing accelerometer waveforms (12/48 kHz) in 1 s blocks."""
    out = []
    for s in _public("load_cwru"):
        hz = 48_000 if "48k" in s.name else 12_000
        n = min(seconds, s.values.shape[0] // hz) * hz
        t = T0 + (np.arange(n) * NS // hz).astype(np.int64)
        sizes = np.full(n // hz, hz, np.int64)
        out.append(Series(f"PLANT1.U2.VE-201.{s.name}", s.values[:n], sizes, t))
    return out


def timed_public(loader: str, prefix: str, block: int, max_n: int) -> list[Series]:
    out = []
    for s in _public(loader):
        n = min(s.values.shape[0], max_n) // block * block
        ticks = s.times[:n].astype("datetime64[ns]").astype(np.int64)
        ticks = ticks - ticks[0] + T0
        out.append(
            Series(
                f"{prefix}.{s.name}",
                s.values[:n],
                np.full(n // block, block, np.int64),
                ticks,
            )
        )
    return out


def scenarios(quick: bool) -> list[Scenario]:
    n_plant = 100 if quick else 300
    p1h = plant(n_plant, 3600, 3600, 1)
    out = [
        Scenario(
            "plant-mix-1h",
            f"{len(p1h)} mixed tags, 1 h of 1 s scans, 1 block each",
            p1h,
        ),
        Scenario(
            "plant-mix-1h-10m",
            "same hour, 10-minute blocks",
            [replace(s, sizes=np.full(6, 600, np.int64)) for s in p1h],
        ),
        Scenario(
            "plant-mix-exc-1d",
            "mixed tags, a day reported on change (deadband), hourly blocks",
            plant_exception_day(60 if quick else 200, 2),
        ),
        Scenario(
            "sparse-1d",
            "status/alarm/SP/mode tags, 1-12 points a day",
            sparse(300 if quick else 1000, 3),
        ),
    ]
    try:
        hyd = hydraulic()
        vib = cwru()
        out += [
            Scenario(
                "hydraulic-10cyc",
                "17 real hydraulic rig channels (1-100 Hz), 10 cycles",
                hyd,
            ),
            Scenario(
                "plant+waveforms",
                "the plant hour + 7 real CWRU vibration waveforms (1 s blocks, 10 s)",
                p1h + vib,
            ),
            Scenario(
                "real-mixed",
                "hydraulic + CWRU vibration + SKAB + UCI appliances (incl. rv1 noise)",
                hyd
                + vib
                + timed_public("load_skab", "SKAB.RIG", 500, 9000)
                + timed_public("load_uci_appliances", "BLDG.APPL", 1000, 19000),
            ),
            Scenario(
                "appliances-8",
                "UCI appliances: 7 smooth sensors + rv1 uniform noise, 19 blocks of 1000",
                timed_public("load_uci_appliances", "BLDG.APPL", 1000, 19000),
            ),
        ]
    except (OSError, FileNotFoundError) as exc:
        print(f"skipping real-data scenarios: {exc}", file=sys.stderr)
    return out


# ---------------------------------------------------------------------------
# Measurements
# ---------------------------------------------------------------------------


def best_time(fn, min_reps: int = 5, min_seconds: float = 0.05) -> float:
    fn()
    best = float("inf")
    total = 0.0
    count = 0
    while count < min_reps or total < min_seconds:
        t0 = time.perf_counter()
        fn()
        dt = time.perf_counter() - t0
        best = min(best, dt)
        total += dt
        count += 1
    return best


def _prep_inputs(sc: Scenario):
    inputs = {
        s.tag: signewton.codec.SeriesInput(
            s.values, s.ticks.view("datetime64[ns]"), s.sizes
        )
        for s in sc.series
    }
    sep_items = [(s.values, s.sizes, s.ticks.view("datetime64[ns]")) for s in sc.series]
    return inputs, sep_items


def run(sc: Scenario, min_reps: int) -> dict:
    tag_bytes = sum(len(s.tag.encode()) + 1 for s in sc.series)
    inputs, sep_items = _prep_inputs(sc)

    def enc_tagged(
        effort: int, order: Literal["shape", "tag", "input"]
    ) -> signewton.codec.EncodedGroup:
        return signewton.codec.encode_tagged(inputs, effort=effort, order=order)

    def enc_separate(effort: int) -> list[bytes]:
        return [
            signewton.codec.encode_blocks(v, sz, times=t, effort=effort).payload
            for v, sz, t in sep_items
        ]

    row: dict = {
        "scenario": sc.name,
        "note": sc.note,
        "series": len(sc.series),
        "blocks": sum(len(s.sizes) for s in sc.series),
        "samples": sc.samples,
        "tag_bytes": tag_bytes,
    }
    sep4 = enc_separate(4)
    row["separate"] = sum(len(g) for g in sep4) + tag_bytes
    for order in ("input", "tag", "shape"):
        g = enc_tagged(4, order).payload
        row[f"tagged_{order}"] = len(g)
        # Effort 4 uses a uniform layout across all series; read bit 0 of series_layouts.
        body = zstandard.ZstdDecompressor().decompress(g[10:])
        row[f"tagged_{order}_byte_planes"] = bool(body[2 * len(sc.series)] & 1)

    for effort in (1, 2, 4, 5, 9):
        key = f"e{effort}"
        g = enc_tagged(effort, "shape").payload
        row[f"{key}_tagged"] = len(g)
        row[f"{key}_tagged_enc_s"] = best_time(
            lambda e=effort: enc_tagged(e, "shape"), min_reps
        )
        sep = sep4 if effort == 4 else enc_separate(effort)
        row[f"{key}_separate"] = sum(len(x) for x in sep) + tag_bytes
        row[f"{key}_separate_enc_s"] = best_time(
            lambda e=effort: enc_separate(e), min_reps
        )

    # Decode times at effort 4 (shape order)
    g = enc_tagged(4, "shape").payload
    probe_tag = sc.series[len(sc.series) // 2].tag
    row["decode_tagged_s"] = best_time(
        lambda: signewton.codec.decode_group(g), min_reps
    )
    row["decode_tagged_view_s"] = best_time(
        lambda: signewton.codec.decode_group(g).series(), min_reps
    )
    row["decode_tagged_one_s"] = best_time(
        lambda: signewton.codec.decode_group(g).series()[probe_tag], min_reps
    )
    row["decode_tagged_all_s"] = best_time(
        lambda: dict(signewton.codec.decode_group(g).series().items()), min_reps
    )
    row["decode_separate_s"] = best_time(
        lambda: [signewton.codec.decode_group(x) for x in sep4], min_reps
    )

    # Round trip: every series decodes bit-identically to encoding it alone
    dec = signewton.codec.decode_group(g).series()
    for s, alone in zip(sc.series, sep4, strict=True):
        a = signewton.codec.decode_group(alone)
        assert np.array_equal(dec[s.tag].values, a.values, equal_nan=True), s.tag
        dec_times = dec[s.tag].times
        assert dec_times is not None
        assert np.array_equal(dec_times.astype(np.int64), s.ticks), s.tag
    return row


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--out", type=Path, default=Path("bench/MULTISERIES_results.json"))
    ap.add_argument("--only", default="")
    args = ap.parse_args()
    assert _compress._rust is not None, "needs the Rust codec"
    rows = []
    for sc in scenarios(args.quick):
        if args.only and sc.name not in args.only.split(","):
            continue
        min_reps = 5
        t0 = time.perf_counter()
        row = run(sc, min_reps)
        print(
            json.dumps(
                {
                    k: row[k]
                    for k in (
                        "scenario",
                        "series",
                        "samples",
                        "separate",
                        "tagged_input",
                        "tagged_tag",
                        "tagged_shape",
                    )
                }
            ),
            f"({time.perf_counter() - t0:.1f} s)",
            flush=True,
        )
        rows.append(row)
        args.out.write_text(json.dumps(rows, indent=1) + "\n")


if __name__ == "__main__":
    main()
