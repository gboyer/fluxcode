# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Garry Boyer
"""Timestamp compression in signewton.codec's time axis (docs/SPEC.md §3) -> report/time.html.

    uv run python make_time_report.py [--reps 30]

Only the time axis: what exact timestamps add to one-minute block groups (60 blocks of 1000 samples,
nominally 1 kHz), for the common clock shapes (a perfect grid, a grid with a few gaps, a noisy
clock) and a few harder ones. The values are fixed (a 4.12 Hz sine); every number is the block group
with times minus the same block group without. Timings are single thread, best of --reps; run on AC
power with nothing else busy. The last section rounds the timestamps first (Params.time_error).
"""

import argparse
import html
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("NUMBA_NUM_THREADS", "1")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO / "tests"), str(REPO / "bench")]

import _fresh_numba_cache  # noqa: E402, F401  (before signewton.codec: a cache keyed on its sources)
import signewton.codec  # noqa: E402
from _signals import CLOCKS, MINUTE, clock_minute, minute  # noqa: E402
from signewton.codec import _format, _reference_decoder  # noqa: E402
from time_axis import patterns  # noqa: E402

from tslab.report.canonical import (  # noqa: E402
    C_PRIMARY,
    C_SECONDARY,
    C_TERTIARY,
    load_canonical,
    plot_zoom_expo,
)
from tslab.report.page import clean_outputs, code_snippet, collapsible_table, compare_tabs, save_fig, shell  # noqa: E402

OUT = Path(__file__).parent / "report"
PUBLIC_RESULTS = Path(__file__).parent / "public_datasets" / "results.json"
BLOCK, BLOCKS = 1000, 60
SERIES = "#2a78d6"  # one series per panel: the reference palette's first slot
IRREGULAR = "#f3c9b5"  # tint behind irregular blocks
PALETTE = ["#2a78d6", "#eb6834", "#1a9e77", "#8f5bd6", "#c43c7a"]  # one per series on the sweep
C_T0 = "#2a78d6"
C_T05 = "#eb6834"
C_T15 = "#1a9e77"
SEEDS = 64  # block groups per clock shape for the distributions
MS = 1_000_000
TIME_ERRORS = (0.0, 0.02, 0.05, 0.1)  # the table's columns
SWEEP_ERRORS = tuple(np.round(np.arange(41) * 0.0025, 4))  # the chart's points: every 0.0025 from 0 to 0.1
SWEPT = ("Noisy clock", "Jitter σ = 10 µs (1%), ns, on round times", "Drift and jitter σ = 10 µs, 37 µs off",
         "Poisson events, mean 1 ms, ns", "Deadband logging, ms grid")  # the chart's lines
SHAPE_LABELS = {
    "grid": "Perfect grid",
    "grid+gaps": "Grid with a few gaps",
    "noisy": "Noisy clock",
}
SHAPE_NOTES = {
    "grid": "Every interval exactly 1 ms: hardware-clocked acquisition, resampled or synthesized series.",
    "grid+gaps": "A perfect grid that sometimes skips: dropped packets, reconnects, a paused logger "
                 "(Poisson, mean 2 gaps per minute, each 5 ms to 3 s).",
    "noisy": "Host timestamps on arrival: 1 ms nominal, σ = 20 µs jitter, µs resolution.",
}


def best_us(func, reps):
    fastest = np.inf
    for _ in range(reps):
        started = time.perf_counter()
        func()
        fastest = min(fastest, time.perf_counter() - started)
    return 1e6 * fastest


def measure(values, ticks, plain_group, reps, plain_times):
    """Bytes, irregular blocks and µs the timestamps add to the values' block group."""
    times = ticks.view("datetime64[ns]")
    group = signewton.codec.encode_group(values, block_len=BLOCK, times=times).payload
    decoded = signewton.codec.decode_group(group)
    assert decoded.times is not None and np.array_equal(decoded.times, times)
    irregular = (_reference_decoder.decode_detailed(group).flags & _format.BLOCK_FLAG_IRREGULAR_TIME) != 0
    row = {"bytes": len(group) - len(plain_group), "irregular": irregular}
    if reps:
        row["encode_us"] = best_us(lambda: signewton.codec.encode_group(values, block_len=BLOCK, times=times), reps) - plain_times[0]
        row["decode_us"] = best_us(lambda: signewton.codec.decode_group(group), reps) - plain_times[1]
    return row


def added(added_us, base_us):
    """An added time with its share of the values-only time, e.g. "+30 µs (+17%)"."""
    return f"+{added_us:.0f} µs (+{100 * added_us / base_us:.0f}%)"


def plot_shapes(examples):
    """Small multiples: the sample interval over one minute per shape, irregular blocks shaded."""
    fig, axes = plt.subplots(len(examples), 1, figsize=(11, 2.3 * len(examples)), layout="constrained")
    for ax, (shape, ticks, row) in zip(axes, examples):
        interval_ms = np.diff(ticks) / 1e6
        for block_idx in np.flatnonzero(row["irregular"]):
            ax.axvspan(block_idx, block_idx + 1, color=IRREGULAR, lw=0, zorder=0)
        ax.plot(np.arange(1, MINUTE) / BLOCK, interval_ms, color=SERIES, lw=1, zorder=2)
        ax.set_xlim(0, BLOCKS)
        if interval_ms.max() / max(interval_ms.min(), 1e-9) > 20:
            ax.set_yscale("log")
            ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda value, _: f"{value:g}"))
        else:
            pad = max(0.02, 0.1 * (interval_ms.max() - interval_ms.min()))
            ax.set_ylim(interval_ms.min() - pad, interval_ms.max() + pad)
        num_irregular = int(row["irregular"].sum())
        ax.set_title(f"{SHAPE_LABELS[shape]}: {row['bytes']:,} bytes for 60,000 timestamps, "
                     f"{num_irregular}/60 irregular blocks", loc="left", fontsize=10)
        ax.set_ylabel("interval (ms)")
        ax.grid(axis="y", color="0.9", lw=0.6)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    axes[-1].set_xlabel("block (1 s each); shaded: irregular blocks, which store per-sample deltas")
    return save_fig(fig, OUT, "time-shapes", "Sample interval over one minute for each clock shape")


def gaps_sweep(values, plain_group):
    """Bytes per block group as the number of gaps on a perfect grid grows."""
    rng = np.random.default_rng(11)
    rows = []
    for num_gaps in (0, 1, 2, 5, 10, 20, 60):
        sizes, irregular = [], []
        for _ in range(16):
            steps = np.ones(MINUTE, np.int64)
            steps[rng.choice(np.arange(1, MINUTE), num_gaps, replace=False)] += rng.integers(5, 3000, num_gaps)
            steps[0] = 0
            ticks = 1_790_000_000_000_000_000 + np.cumsum(steps) * 1_000_000
            row = measure(values, ticks, plain_group, 0, None)
            sizes.append(row["bytes"])
            irregular.append(int(row["irregular"].sum()))
        rows.append((num_gaps, float(np.median(irregular)), float(np.median(sizes))))
    return rows


def rounding_cases(examples):
    """(label, ticks) for the rounding section: the common shapes' examples, jittered clocks on round
    times and free-running, drift, and two shapes without a grid (as in bench/time_axis.py)."""
    harder = dict(patterns(np.random.default_rng(0)))
    index = np.arange(MINUTE)
    jitter = np.round(np.random.default_rng(1).normal(0, 10_000, MINUTE)).astype(np.int64)
    lattice_jitter = np.random.default_rng(2).normal(0, 0.005, MINUTE)
    start = 1_790_000_000_000_000_000
    return [(SHAPE_LABELS[shape], ticks) for shape, ticks, _ in examples] + [
        ("Jitter σ = 10 µs (1%), ns, on round times", harder["jitter σ=10 µs, ns resolution"]),
        ("The same, free-running: 50 µs off the epoch's grid",
         np.maximum.accumulate(start + 50_000 + index * MS + jitter)),
        ("Drifting clock (0.99998 ms)", harder["drifting clock (0.99998 ms)"]),
        ("Drift and jitter σ = 10 µs, 37 µs off",
         np.maximum.accumulate(start + 37_000 + np.round(index * 0.99998731 * MS).astype(np.int64) + jitter)),
        ("Poisson events, mean 1 ms, ns", harder["Poisson events, mean 1 ms, ns"]),
        ("Deadband logging, ms grid", harder["deadband logging, ms grid"]),
    ] + [(f"{hz} Hz clock, jitter 0.5% (no 1-2-5 step divides the period)",
          np.maximum.accumulate(start + np.round(index * 1e9 / hz + lattice_jitter * 1e9 / hz).astype(np.int64)))
         for hz in (1024, 60)]


def measure_rounded(values, ticks, plain_group, time_error, reps, plain_times):
    """Bytes, irregular blocks, the largest move (in mean intervals) and µs the timestamps add when
    rounded to the time error."""
    times = ticks.view("datetime64[ns]")
    params = signewton.codec.Params(time_error=time_error)
    group = signewton.codec.encode_group(values, params, block_len=BLOCK, times=times).payload
    decoded = signewton.codec.decode_group(group)
    rounded = decoded.times.view(np.int64)
    assert np.all(np.diff(rounded) >= 0), "rounded times out of order"
    irregular = (_reference_decoder.decode_detailed(group).flags & _format.BLOCK_FLAG_IRREGULAR_TIME) != 0
    row = {"bytes": len(group) - len(plain_group), "irregular": irregular,
           "moved": float(np.abs(rounded - ticks).max() / np.mean(np.diff(ticks)))}
    if reps:
        row["encode_us"] = best_us(lambda: signewton.codec.encode_group(values, params, block_len=BLOCK, times=times), reps) - plain_times[0]
        row["decode_us"] = best_us(lambda: signewton.codec.decode_group(group), reps) - plain_times[1]
    return row


def build_time_expo(noisy_ticks):
    """Render 3 in-place compare-tab SVGs showing sample intervals (dt) before/after time_error rounding."""
    imu = load_canonical("imu")
    skab = load_canonical("skab")
    binance = load_canonical("binance")

    cases = [
        ("Smartphone IMU (~50 Hz, jittered)", imu.values, imu.times_ns, (0, len(imu.values)), (200, 400), "ms", False, "real 16–177 ms phone jitter"),
        ("SKAB Industrial (1 Hz PLC)", skab.values[:3600], skab.times_ns[:3600], (0, 3600), (900, 1200), "s", False, "1 Hz PLC w/ occasional drops"),
        ("Binance BTC Trades (irregular)", binance.values[:12000], binance.times_ns[:12000], (0, 12000), (4000, 4300), "ms", False, "irregular arrivals — left untouched"),
        ("Synthetic: Noisy 1 kHz clock (σ=20 µs)", np.zeros(len(noisy_ticks)), noisy_ticks, (0, 60000), (10000, 10500), "ms", True, "2% jitter snapping onto 1 ms grid"),
    ]
    settings = [
        ("exact", "Exact (time_error=0)", 0.0, C_PRIMARY, "exact timestamps"),
        ("t05", "Recommended (time_error=0.05)", 0.05, C_SECONDARY, "time_error=0.05"),
        ("t15", "Coarse (time_error=0.15)", 0.15, C_TERTIARY, "time_error=0.15"),
    ]

    # Precompute locked zoomed dt y-limits per clock
    y_ylims = []
    for _, _, ticks, _, (z0, z1), dt_unit, _, _ in cases:
        scale = 1e9 if dt_unit == "s" else 1e6
        dt = np.diff(ticks[z0:z1]) / scale
        lo, hi = float(dt.min()), float(dt.max())
        pad = max(0.08 * (hi - lo), 0.01 if dt_unit == "ms" else 0.05)
        y_ylims.append((max(0.0, lo - pad), hi + pad))

    tab_items = []
    for slug_name, pill_label, te, color, comp_label in settings:
        rows = []
        for (label, vals, ticks, (o0, o1), (z0, z1), dt_unit, is_synth, note), y_ylim in zip(cases, y_ylims):
            times = ticks.view("datetime64[ns]")
            blk = min(1000, len(vals))
            plain = signewton.codec.encode_group(vals, block_len=blk).payload
            grp = signewton.codec.encode_group(vals, signewton.codec.Params(time_error=te), block_len=blk, times=times).payload
            dec_t = signewton.codec.decode_group(grp).times.view(np.int64)
            ts_bps = 8.0 * (len(grp) - len(plain)) / len(vals)
            max_shift_ms = float(np.max(np.abs(dec_t - ticks))) / 1e6
            shift_str = "exact (0 shift)" if max_shift_ms == 0.0 else f"max shift {max_shift_ms:.3g} ms"

            scale = 1e9 if dt_unit == "s" else 1e6
            dt_raw = np.diff(ticks) / scale
            dt_dec = np.diff(dec_t) / scale
            idx_ov = np.arange(o0, min(o1, len(dt_raw)))
            idx_zm = np.arange(z0, min(z1, len(dt_raw)))

            rows.append({
                "title": f"{label} — +{ts_bps:.2f} bps · {shift_str}",
                "zoom_title": f"Zoomed sample interval dt ({note})",
                "t_ov": idx_ov,
                "y_raw_ov": dt_raw[idx_ov],
                "y_comp_ov": dt_dec[idx_ov],
                "t_zm": idx_zm - z0,
                "y_raw_zm": dt_raw[idx_zm],
                "y_comp_zm": dt_dec[idx_zm],
                "zoom_span_ov": (float(z0), float(z1)),
                "ov_xlabel": "sample index",
                "zm_xlabel": "zoomed samples",
                "ylabel": f"dt ({dt_unit})",
                "y_ylim_zm": y_ylim,
                "is_synthetic": is_synth,
            })
        fig = plot_zoom_expo(rows, comp_color=color, comp_label=comp_label)
        img = save_fig(fig, OUT, f"time-expo-{slug_name}", f"Timestamps Data Expo: {pill_label}")
        if slug_name == "exact":
            cap = (
                "<b>Exact (<code>time_error=0</code>):</b> Every timestamp decodes bit-for-bit identically. "
                "Switch to <b>0.05</b> or <b>0.15</b> above to watch measurement jitter flatten onto a clean grid "
                "while irregular Binance trades stay untouched."
            )
        elif slug_name == "t05":
            cap = (
                "<b>Recommended (<code>time_error=0.05</code>):</b> Smooths small clock jitter within 5% of the interval "
                "while leaving irregular exchange arrivals (Binance) unmodified."
            )
        else:
            cap = (
                "<b>Coarse (<code>time_error=0.15</code>):</b> The synthetic 2% noisy clock collapses completely onto a flat "
                "1.000 ms grid (+0.004 bps), and real Smartphone IMU jitter shrinks by ~1.7 bps."
            )
        tab_items.append((pill_label, img, cap))
    return compare_tabs("Compare timestamp rounding in place:", tab_items)


def plot_rounding(sweep):
    """Error vs. size tradeoff: realized max timestamp shift (%, log, down is less error) vs timestamp bits/sample (linear)."""
    fig, ax = plt.subplots(figsize=(11, 4.4), layout="constrained")
    zero_floor = 0.015  # display floor for exact (0% realized shift) on log axis
    for color, (label, pts_raw) in zip(PALETTE, sweep):
        # Deduplicate identical (size, realized_error) operating points where raising time_error did not change the grid
        seen = set()
        pts = []
        for nbytes, moved in pts_raw:
            bps = 8.0 * nbytes / MINUTE
            err = zero_floor if moved == 0.0 else max(100.0 * moved, zero_floor * 1.35)
            key = (nbytes, round(moved, 7))
            if key not in seen:
                seen.add(key)
                pts.append((bps, err))
        xs, ys = zip(*pts)
        if len(pts) == 1:
            ax.scatter(xs, ys, color=color, marker="s", s=54, edgecolor="k", lw=0.7, zorder=5, label=f"{label} (unchanged, exact)")
        else:
            ax.plot(xs, ys, color=color, lw=1.7, marker="o", ms=3.8, label=label)
    ax.set_yscale("log")
    ax.set_ylim(zero_floor * 0.65, 16.0)
    yticks = [zero_floor, 0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 5.0, 10.0]
    ax.set_yticks(yticks)
    ax.set_yticklabels(["0* (exact)" if y == zero_floor else f"{y:g}%" for y in yticks])
    ax.axhline(zero_floor * 1.22, color="#999", lw=0.7, ls=":")
    ax.set_xlabel("timestamp size added (bits / sample, linear — left is smaller)")
    ax.set_ylabel("realized max shift (% of mean interval, log — down is less error)")
    ax.set_title("Timestamp error vs. size tradeoff: realized max shift across time_error ∈ [0, 0.10] (lower-left is better)", loc="left", fontsize=10.2, fontweight="bold")
    ax.grid(color="0.9", lw=0.6, which="both")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.legend(frameon=False, fontsize=8.6, loc="upper right")
    return save_fig(fig, OUT, "time-rounding", "Realized timestamp error (%) vs bits per sample added")


def plot_real_clocks(ts_rows):
    """Grouped horizontal bar chart of timestamp cost (bits/sample added) across real-world clocks."""
    labels = [f"{r['group']} / {r['series']} ({r['clock_type']})" for r in ts_rows]
    exact = [float(r["exact_times"]) - float(r["values_only"]) for r in ts_rows]
    t05 = [float(r["time_error_005"]) - float(r["values_only"]) for r in ts_rows]
    t15 = [float(r["time_error_015"]) - float(r["values_only"]) for r in ts_rows]

    y = np.arange(len(labels))
    bar_h = 0.25
    fig, ax = plt.subplots(figsize=(11, 4.6), layout="constrained")
    ax.barh(y - bar_h, exact, height=bar_h, color=C_T0, label="exact timestamps (default)")
    ax.barh(y, t05, height=bar_h, color=C_T05, label="time_error=0.05 (5%, recommended)")
    ax.barh(y + bar_h, t15, height=bar_h, color=C_T15, label="time_error=0.15 (15%)")

    for yi, ex, r05, r15 in zip(y, exact, t05, t15):
        if ex < 0.1:
            ax.text(ex + 0.12, yi, f"+{ex:.3f} bps", va="center", ha="left", fontsize=8, color="0.35")
        elif abs(ex - r15) > 0.1:
            ax.text(ex + 0.12, yi - bar_h, f"+{ex:.2f}", va="center", ha="left", fontsize=8)
            ax.text(r15 + 0.12, yi + bar_h, f"+{r15:.2f} (−{ex - r15:.2f})", va="center", ha="left", fontsize=8, color=C_T15)
        else:
            ax.text(ex + 0.12, yi, f"+{ex:.2f} bps", va="center", ha="left", fontsize=8)

    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=8.8)
    ax.invert_yaxis()
    ax.set_xlim(0, max(exact) + 2.4)
    ax.set_xlabel("timestamp cost added over values-only (bits / sample)")
    ax.set_title("Real-world clock cost: regular, gapped, jittered IMU, and irregular exchange ticks", loc="left", fontsize=11)
    ax.grid(axis="x", color="0.9", lw=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.legend(frameon=False, loc="upper right", fontsize=9)
    return save_fig(fig, OUT, "time-real-clocks", "Timestamp bits/sample added across real-world clocks")


def render_real_clocks_table(ts_rows):
    h = [
        "<table><tr><th class='l'>dataset (channel)</th><th>N</th><th class='l'>clock type</th>"
        "<th>values only</th><th>+ exact times</th><th>exact cost</th>"
        "<th>+ time_error=0.05</th><th>5% cost</th><th>+ time_error=0.15</th></tr>"
    ]
    for r in ts_rows:
        vo = float(r["values_only"])
        ex = float(r["exact_times"])
        t05 = float(r["time_error_005"])
        t15 = float(r["time_error_015"])
        cls = " class='best'" if ex - t15 > 0.1 else ""
        h.append(
            f"<tr><td>{html.escape(r['group'])} / <code>{html.escape(r['series'])}</code></td>"
            f"<td>{int(r['n']):,}</td><td class='l'>{html.escape(r['clock_type'])}</td>"
            f"<td>{vo:.2f}</td><td>{ex:.2f}</td><td>+{ex - vo:.3f}</td>"
            f"<td>{t05:.2f}</td><td>+{t05 - vo:.3f}</td><td{cls}>{t15:.2f}</td></tr>"
        )
    h.append("</table>")
    return "".join(h)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--reps", type=int, default=30)
    args = parser.parse_args()
    values = minute("sin-4.12hz", 1)
    plain_group = signewton.codec.encode_group(values, block_len=BLOCK).payload
    plain_times = (best_us(lambda: signewton.codec.encode_group(values, block_len=BLOCK), args.reps),
                   best_us(lambda: signewton.codec.decode_group(plain_group), args.reps))

    examples = []
    for shape in CLOCKS:
        # The example: the first seed whose block group is typical of the shape (median size)
        rows = [(seed, measure(values, clock_minute(shape, seed), plain_group, 0, None)) for seed in range(SEEDS)]
        sizes = np.array([row["bytes"] for _, row in rows])
        seed = rows[int(np.argsort(sizes)[len(sizes) // 2])][0]
        ticks = clock_minute(shape, seed)
        example = measure(values, ticks, plain_group, args.reps, plain_times)
        example["sizes"] = sizes
        example["e05"] = measure_rounded(values, ticks, plain_group, 0.05, args.reps, plain_times)
        examples.append((shape, ticks, example))
        print(f"{shape}: example seed {seed}, {example['bytes']} bytes (e=0.05: {example['e05']['bytes']} B)", flush=True)

    others = []
    for name, ticks in patterns(np.random.default_rng(0))[3:]:
        ex_row = measure(values, ticks, plain_group, args.reps, plain_times)
        e05_row = measure_rounded(values, ticks, plain_group, 0.05, args.reps, plain_times)
        others.append((name, ex_row, e05_row))
        print(f"{name}: {ex_row['bytes']} bytes (e=0.05: {e05_row['bytes']} B)", flush=True)
    sweep = gaps_sweep(values, plain_group)

    cases = rounding_cases(examples)
    rounded = []
    for label, ticks in cases:
        rounded.append((label, [measure_rounded(values, ticks, plain_group, e, args.reps, plain_times)
                                for e in TIME_ERRORS]))
        print(f"{label}: " + ", ".join(f"{row['bytes']} B" for row in rounded[-1][1]), flush=True)
    rounding_sweep = [
        (label, [(r["bytes"], r["moved"]) for e in SWEEP_ERRORS for r in [measure_rounded(values, ticks, plain_group, e, 0, None)]])
        for label, ticks in cases if label in SWEPT
    ]
    ts_rows = json.loads(PUBLIC_RESULTS.read_text(encoding="utf-8")).get("timestamps", []) if PUBLIC_RESULTS.exists() else []
    write_report(examples, others, sweep, rounded, rounding_sweep, ts_rows, len(plain_group), plain_times, args.reps)


def write_report(examples, others, sweep, rounded, rounding_sweep, ts_rows, plain_bytes, plain_times, reps):
    clean_outputs(OUT, ("time.html", "time-*.svg"))
    expo_html = build_time_expo(examples[2][1])
    chart = plot_shapes(examples)
    real_chart = plot_real_clocks(ts_rows) if ts_rows else ""
    rounding_chart = plot_rounding(rounding_sweep)
    noisy_rounded = next(rows for label, rows in rounded if label == SHAPE_LABELS["noisy"])
    grid_bytes = examples[0][2]["bytes"]
    intro = f"""<p>Storing 64-bit timestamps alongside sensor values (64 bits/sample raw) can easily cost more than
the values themselves—especially on jittered host clocks. <code>signewton.codec</code>'s time axis
(<a href="spec.html#3-time-axis">SPEC §3</a>) compresses regular and gapped clocks to <b>&lt;0.03 bits/sample</b>
({grid_bytes} bytes for 60,000 samples). When minor clock jitter is just acquisition noise rather than signal,
setting <b><code>Params(time_error=0.05)</code></b> snaps typical jittered clocks onto clean grids while leaving
clean grids and irregular event streams untouched.</p>
{code_snippet("Quickstart: compressing timestamps", '''import signewton.codec as sc

# Exact timestamps (default): <0.03 bps on regular/gapped clocks
grp = sc.encode_group(values, times=times, block_len=1000)
# Recommended for jittered clocks: snap jitter within 5% of nominal interval
grp = sc.encode_group(values, params=sc.Params(time_error=0.05), times=times)''')}
<p class='muted'>Synthetic timing measurements isolate the time axis over 60,000 samples (60 blocks of 1,000 at 1 kHz)
relative to values-only ({plain_bytes:,} B, {plain_times[0]:.0f} µs encode, {plain_times[1]:.0f} µs decode).</p>"""
    shapes_tbl = [f"<table><tr><th class='l'>shape</th><th class='l'>what it is</th>"
                  "<th>exact: bytes (bps)</th><th>exact: vs values</th>"
                  "<th>time_error=0.05: bytes (bps)</th><th>5%: vs values</th>"
                  "<th>irregular blocks</th><th>encode added (exact)</th><th>decode added (exact)</th></tr>"]
    for shape, _, row in examples:
        e05 = row["e05"]
        shapes_tbl.append(
            f"<tr><td>{SHAPE_LABELS[shape]}</td><td class='l'>{SHAPE_NOTES[shape]}</td>"
            f"<td>{row['bytes']:,} ({8 * row['bytes'] / MINUTE:.3f})</td>"
            f"<td>+{100 * row['bytes'] / plain_bytes:.1f}%</td>"
            f"<td>{e05['bytes']:,} ({8 * e05['bytes'] / MINUTE:.3f})</td>"
            f"<td>+{100 * e05['bytes'] / plain_bytes:.1f}%</td>"
            f"<td>{int(row['irregular'].sum())}/60</td>"
            f"<td>{added(row['encode_us'], plain_times[0])}</td>"
            f"<td>{added(row['decode_us'], plain_times[1])}</td></tr>"
        )
    shapes_tbl.append(f"</table><p class='muted'>Each example is the median-size block group across {SEEDS} seeds for that shape. "
                      f"Timings are single-threaded, best of {reps} runs on an Apple M3; added-time percentages "
                      f"are relative to the values-only encode ({plain_times[0]:.0f} µs) and decode ({plain_times[1]:.0f} µs). "
                      f"<i>vs values</i> shows timestamp bytes as a percentage added over the {plain_bytes:,} value bytes.</p>")

    h = [f"""<h2 id="expo">1. Data expo: see the jitter collapse</h2>
<p>Sample intervals (<code>dt</code>) zoomed out (left) and zoomed in with a synchronized <code>dt_decoded − dt_raw</code>
residual strip (right) across three real-world clocks and a synthetic 2% noisy clock. Flip between <b>Exact</b>,
<b>0.05</b>, and <b>0.15</b> to watch acquisition jitter snap onto a clean grid while irregular Binance trade arrivals
stay untouched.</p>
{expo_html}"""]

    h.append(f"""<h2 id="rounding">2. Error vs. size tradeoffs</h2>
<p>Sweeping <code>Params.time_error</code> from 0 to 0.10 and plotting the <b>realized</b> maximum timestamp shift
(% of mean interval, log — down is less error) against timestamp size added (bits/sample, linear — left is smaller).
Each distinct marker is a discrete 1-2-5 grid or custom lattice chosen by the encoder; deadband logging sits at a single
exact point because no coarser step satisfies its local-interval bound below <code>time_error=0.5</code>.</p>
{rounding_chart}""")

    if ts_rows:
        h.append(f"""<h3 id="real-clocks">Real-world clocks</h3>
<p>Across real public datasets (regular grids, gapped buoys and PLCs, jittered ~50 Hz smartphone IMUs, and irregular
millisecond exchange trades), this chart compares the extra bits/sample added by exact timestamps,
<code>time_error=0.05</code> (recommended), and <code>time_error=0.15</code>.</p>
{real_chart}
{render_real_clocks_table(ts_rows)}
<ul>
<li><b>Regular and gapped clocks add minimal overhead:</b> UCI Power (2.08M rows, 1-min), UCI AirQuality (1-h),
UCI Appliances (10-min), ERA5 (1-h), and NOAA Buoy (10-min with gaps) add only <b>+0.006 to +0.039 bps</b>.
SKAB's 1 Hz industrial PLC clock has occasional drops and drift, adding <b>+0.773 bps</b>.</li>
<li><b>Jittered smartphone IMU clocks benefit from <code>time_error</code>:</b> Real ~50 Hz phone clocks
(<code>dt</code> 16–177 ms) cost <b>+7.92 to +8.98 bps</b> exact; <code>Params(time_error=0.15)</code> smooths out
hardware jitter and saves <b>~1.65–1.68 bps</b>.</li>
<li><b>Irregular event clocks stay exact (Binance trades):</b> 1.11M irregular millisecond trade ticks add
<b>+5.94 bps</b> (<b>8.96 bps</b> total with exact cent prices). Because trade arrivals have no periodic cadence,
<code>time_error=0.05</code> and <code>0.15</code> leave them unmodified.</li>
</ul>""")

    h.append(f"""<h2 id="shapes">3. Other metrics: common clock shapes, gaps &amp; harder patterns</h2>
<p>In practice, most time series fall on either a perfect grid or a grid with occasional gaps. A noisy clock—such as
host arrival timestamps—is the third common case, and the only one where exact timestamps take more space than the
values themselves. Setting <code>time_error=0.05</code> cuts typical 1% jittered clocks by two orders of magnitude, while
the heavy 2% (σ = 20 µs) noisy clock drops from {examples[2][2]['bytes']:,} B to {examples[2][2]['e05']['bytes']:,} B
at 5% and {noisy_rounded[3]['bytes']:,} B at 10%.</p>
{chart}
{"".join(shapes_tbl)}
<ul>
<li><b>Perfect grid</b> takes {grid_bytes} bytes for 60,000 timestamps regardless of start time, step size, or tick unit.</li>
<li><b>A few gaps</b> turn only the affected blocks irregular, adding roughly 20 to 60 bytes per gap (<a href="#gaps">Cost per gap</a>).</li>
<li><b>Noisy clock</b> jitter at σ = 20 µs carries ~6.4 bits of entropy/sample (exact uses 7.1 bits); <code>time_error=0.1</code> snaps it cleanly onto the grid.</li>
</ul>""")

    gaps_tbl = ["<table><tr><th>gaps (in 60,000 samples)</th><th>avg samples / gap</th><th>irregular blocks</th>"
                "<th>bytes</th><th>bits/sample</th><th>bytes per gap</th></tr>"]
    base = sweep[0][2]
    for num_gaps, irregular, size in sweep:
        per_gap = f"{(size - base) / num_gaps:.0f}" if num_gaps else "—"
        spg = f"{MINUTE // num_gaps:,}" if num_gaps else "—"
        gaps_tbl.append(f"<tr><td>{num_gaps}</td><td>{spg}</td><td>{irregular:.0f}/60</td><td>{size:,.0f}</td>"
                        f"<td>{8 * size / MINUTE:.3f}</td><td>{per_gap}</td></tr>")
    gaps_tbl.append("</table>")
    h.append(f"<h2 id='gaps'>Cost per gap</h2><p>A 1 ms grid of <b>60,000 samples</b> (60 blocks of 1,000) with "
             "<i>k</i> gaps inserted (each lasting 5 ms to 3 s), showing the median across 16 block groups per row. "
             "Every row has the same 60,000 samples so bits/sample and bytes per gap stay directly comparable as gap "
             "density increases.</p>"
             + "".join(gaps_tbl))

    harder_tbl = ["<table><tr><th class='l'>timestamps</th><th>exact: bytes (bps)</th><th>exact: vs values</th>"
                  "<th>time_error=0.05: bytes (bps)</th><th>5%: vs values</th>"
                  "<th>irregular blocks</th><th>encode added (exact)</th><th>decode added (exact)</th></tr>"]
    for name, row, e05 in others:
        harder_tbl.append(
            f"<tr><td>{name}</td>"
            f"<td>{row['bytes']:,} ({8 * row['bytes'] / MINUTE:.3f})</td>"
            f"<td>+{100 * row['bytes'] / plain_bytes:.1f}%</td>"
            f"<td>{e05['bytes']:,} ({8 * e05['bytes'] / MINUTE:.3f})</td>"
            f"<td>+{100 * e05['bytes'] / plain_bytes:.1f}%</td>"
            f"<td>{int(row['irregular'].sum())}/60</td>"
            f"<td>{added(row['encode_us'], plain_times[0])}</td>"
            f"<td>{added(row['decode_us'], plain_times[1])}</td></tr>"
        )
    harder_tbl.append("</table>")
    h.append("""<h2 id="harder">Harder shapes</h2>
<p>For comparison, here are patterns from <code>bench/time_axis.py</code> that produce many more irregular blocks. Only
patterns with random intervals end up larger than the values—and with <code>time_error=0.05</code>, the 1% jittered
clock collapses from 120 KB down to a regular grid. Percentages under <i>vs values</i> are relative to the values-only
size; timing percentages are relative to values-only encode and decode times.</p>"""
             + "".join(harder_tbl)
             + """<p class='muted'>A 1% drop rate and a drifting clock stay compact because their intervals only take
two or three distinct values. Jitter, Poisson events, and deadband logging have random intervals, and nanosecond
resolution costs more than microsecond resolution whenever the jitter actually extends down to nanoseconds.</p>""")

    h.append(f"""<h2 id="how">4. Deep dive: how timestamps &amp; <code>time_error</code> work</h2>
<ul>
<li>Each block records a start timestamp, a step, and a reference. The step is the GCD of the block's intervals, and
dividing each interval by that step produces a quotient written as the reference plus a residual. When all 999 intervals
in a block are equal, every quotient matches the reference and the block is <b>regular</b>, needing no residual data
(24 bytes before compression, and only a few bytes after). Any other block is <b>irregular</b> and stores its zigzagged
residuals across 32 bit planes—or 64 in the rare <i>long</i> block where a residual reaches 2<sup>32</sup> or more (a
multi-second gap in nanosecond ticks). Most planes are zero, and zstd strips them away.</li>
<li>The reference is chosen per block as either the rounded mean or the minimum. The mean works best for symmetric
jitter around a center, while the minimum suits skewed distributions (such as gaps, events, or deadband logging) where
the mean sits away from most intervals. Without a reference, intervals wobbling near 1,000 flip several bit planes at
once, costing roughly a bit per sample.</li>
<li>A gap only affects its own block; the blocks before and after it remain regular.</li>
<li>Tick resolution is effectively free because the GCD factors out the grid, so a 1 ms grid costs the same whether
stored in nanoseconds, microseconds, or milliseconds.</li>
<li>Block starts are delta-encoded from the previous block's start, so the 60 starts of a regular block group compress
to just a few bytes.</li>
</ul>""")

    round_tbl = ["<table><tr><th class='l'>timestamps</th>" + "".join(
        f"<th>{'exact' if e == 0 else f'e = {e:g}'}</th>" for e in TIME_ERRORS) + "</tr>"]
    for label, rows in rounded:
        cells = []
        for e, row in zip(TIME_ERRORS, rows):
            moved = "" if e == 0 else f" · max {row['moved']:.3f}"
            cells.append(f"<td>{row['bytes']:,} B · {int(row['irregular'].sum())}/60<br><span class='muted'>"
                         f"{added(row['encode_us'], plain_times[0])}{moved}</span></td>")
        round_tbl.append(f"<tr><td>{label}</td>{''.join(cells)}</tr>")
    round_tbl.append(f"</table><p class='muted'>Each cell shows the bytes added by timestamps and the number of irregular "
                     f"blocks out of 60, followed by the added encode time (as a percentage of the {plain_times[0]:.0f} µs "
                     f"values-only encode) and the largest timestamp shift in mean intervals. Timings are single-threaded, "
                     f"best of {reps} runs on an Apple M3. The chart samples <i>e</i> every 0.0025.</p>")
    by_label = dict(rounded)
    col = {e: idx for idx, e in enumerate(TIME_ERRORS)}

    def cell(label, e, key="bytes"):
        return by_label[label][col[e]][key]

    def check_cost(label):  # what rounding adds over exact times on a block group already on a grid
        return added(cell(label, 0.05, "encode_us") - cell(label, 0.0, "encode_us"), plain_times[0])
    jitter_bytes = [cell(label, 0.05) for label in ("Jitter σ = 10 µs (1%), ns, on round times",
                                                   "The same, free-running: 50 µs off the epoch's grid")]
    drift = "Drift and jitter σ = 10 µs, 37 µs off"
    events = "Poisson events, mean 1 ms, ns"
    events_ratio = cell(events, 0.0) / cell(events, 0.05)
    lattice_labels = [label for label in by_label if "no 1-2-5 step" in label]
    lattice_text = "; ".join(
        f"{label.split(',')[0]}: {cell(label, 0.0):,} → {cell(label, 0.05):,} bytes at 0.05 and {cell(label, 0.1):,} at 0.1"
        for label in lattice_labels)
    h.append(f"""<h3 id="time-error-mechanics">Params.time_error mechanics &amp; full sweep table</h3>
<p>When timestamp jitter is just measurement noise, <code>Params(time_error=e)</code> allows signewton.codec to round
timestamps (<i>e</i> ranges from 0 to 0.5, with 0 keeping them exact). Each block gets a coarse, consistent step where
at least 95% of timestamps stay within <i>e</i> of their own adjacent interval and no timestamp moves more than <i>e</i>
of the block's mean interval. Sample values are left untouched and the wire format stays identical, so the decoder simply
reads ordinary timestamps.</p>
<ul>
<li><b>Validation rule.</b> No timestamp may move by more than <i>e</i> mean intervals (the block span divided by its
interval count, with 2% slack), and at most 1 in 20 may move by more than <i>e</i> times its own local interval (the
shorter of the two intervals on either side). Only unusually close timestamps can exceed <i>e</i> relative to their local
interval, and even then they remain bounded by the block mean.</li>
<li><b>Candidate search.</b> The encoder tries candidates in order and takes the first one that passes. First, it checks
the lattice continuing the previous block if that block was regular on the same clock. Next, it tries a 1-2-5 grid
(1, 2, 5, 10, 20, … ticks), starting at the coarsest step up to 2<i>e</i> mean intervals (which clocks usually pass) or
stepping down from a short sampled interval (the 3rd smallest of 15) until it passes. Each grid uses the clock's own
phase—a multiple of one-tenth of the step, carried over from the previous block unless another fits clearly better—so
free-running and drifting clocks snap to their own grids rather than the epoch's. Finally, for clocks whose period no
1-2-5 step divides (such as 1024 Hz or 60 Hz, where rounded intervals would alternate), it tries a custom lattice using
the clock's typical interval as the period.</li>
<li><b>Smooth degradation.</b> Once <i>e</i> reaches roughly 5× the clock's relative jitter (σ divided by the interval),
a jittered clock snaps onto a regular grid and stores no residuals. Below that point, size drops in discrete steps as
each finer 1-2-5 grid becomes eligible, so even a small tolerance still helps.</li>
<li><b>No-op on clean grids.</b> Regular blocks are skipped entirely, and timestamps already on a grid are never
altered.</li>
<li><b>Ordering and mutations.</b> Timestamp order is preserved across blocks and block groups, and within time blocks
every sample stays in its original block (a timestamp that would round past the end is clamped to the end).</li>
</ul>
{collapsible_table("Show full Params.time_error sweep table (11 clock patterns)", "".join(round_tbl), open_by_default=False)}
<ul>
<li><b>Jittered clocks</b> drop from roughly 120 KB to {min(jitter_bytes)}–{max(jitter_bytes)} bytes once <i>e</i>
reaches about 5σ (0.05 here), whether aligned to round times or free-running. When drift is also present, the phase
tracks the clock block by block, reaching {cell(drift, 0.05):,} bytes at 0.05 and {cell(drift, 0.1):,} bytes at 0.1.
Becoming regular speeds up encoding as well because regular blocks skip residual coding.</li>
<li><b>Non-1-2-5 clocks</b> snap to their own custom lattices once <i>e</i> covers the jitter (around 5σ):
{lattice_text}.</li>
<li><b>Already-regular grids</b> do not change, though verifying them has a small CPU cost: {check_cost("Perfect grid")}
per block group on a perfect grid (checking order and regularity) and {check_cost("Grid with a few gaps")} when there
are a few gaps (attempting to round the irregular blocks).</li>
<li><b>The noisy clock</b> (σ = 20 µs, or 2%) needs <i>e</i> = 0.1 to land cleanly on its grid; at 0.05, about 1% of its
timestamps still fall onto a neighboring grid point.</li>
<li><b>Events and deadband logging</b> have no underlying clock grid, though rounding still trims low-order bits
(Poisson events shrink by {events_ratio:.1f}× at 0.05). Because Poisson events contain many tight pairs and 95% of
timestamps must stay within <i>e</i> of their local interval, they get a finer step than a periodic clock at the same
<i>e</i>. Deadband timestamps already sit on a 1 ms grid mostly a few milliseconds apart, so any coarser step violates
the local-interval bound for too many points; below <i>e</i> = 0.5 it saves nothing and costs
{added(cell("Deadband logging, ms grid", 0.05, "encode_us") - cell("Deadband logging, ms grid", 0.0, "encode_us"), plain_times[0])}
per block group at 0.05 to check.</li>
</ul>
<p class='muted'>For the measurements behind these design choices (1-2-5 steps over powers of two, no value
interpolation or resampling, and per-block phases), see
<a href="https://github.com/gboyer/signewton/blob/main/docs/TUNING.md#time-error">docs/TUNING.md (Time error)</a>.</p>""")
    toc = [
        ("expo", "1. Data expo: see the jitter collapse", []),
        ("rounding", "2. Error vs. size tradeoffs", [("real-clocks", "Real-world clocks")] if ts_rows else []),
        ("shapes", "3. Other metrics: clock shapes, gaps & harder patterns", [("gaps", "Cost per gap"), ("harder", "Harder shapes")]),
        ("how", "4. Deep dive: how timestamps & time_error work", [("time-error-mechanics", "Params.time_error mechanics")]),
    ]
    (OUT / "time.html").write_text(shell("Timestamps: compressing the time axis", intro, toc, "\n".join(h), active="time"))
    print(f"wrote {OUT / 'time.html'}")


if __name__ == "__main__":
    main()
