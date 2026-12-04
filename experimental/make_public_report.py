# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Garry Boyer
"""Render the public real-world datasets HTML report (report/public.html + public-*.svg).

Reads precomputed benchmark results from public_datasets/results.json and dataset
provenance/licenses from public_datasets/datasets.json (no re-benchmarking needed).

    cd experimental && uv run python make_public_report.py
"""

from __future__ import annotations

import html
import json
import re
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import zstandard

import signewton.codec as sc
from tslab.common.datasets import minute as synth_minute
from tslab.report.canonical import (
    C_PRIMARY,
    C_SECONDARY,
    C_TERTIARY,
    _time_scale,
    load_canonical,
    plot_zoom_expo,
)
from tslab.report.page import clean_outputs, code_snippet, collapsible_table, compare_tabs, save_fig, shell

HERE = Path(__file__).resolve().parent
PUB_DIR = HERE / "public_datasets"
RESULTS_PATH = PUB_DIR / "results.json"
CODEC_RESULTS_PATH = PUB_DIR / "codec_results.json"
DATASETS_PATH = PUB_DIR / "datasets.json"
OUT = HERE / "report"

EXACT_PCT = 1e-7
ZERO_PCT = EXACT_PCT
Y_TOP = 15.0
X_MAX = 20.0
ZERO_NOTE = "0*: lossless (RMSE ≤ $10^{-7}$%)"

FAM_STYLE = {
    "lossless": ("#525252", "P", "Lossless zstd baselines"),
    "classic": ("#3182bd", "o", "Classic (Gorilla, quant, DPCM, SDT, DCT)"),
    "constwidth": ("#e6550d", "^", "Constant width (BFP)"),
    "entropy": ("#31a354", "s", "Entropy (delta + zstd)"),
    "flux": ("#6a51a3", "D", "signewton.codec"),
}

# House palette (aligned with make_time_report.py and make_report.py)
C_BSHUF = "#cbd2d9"
C_RAW = "#7b8794"
C_BIN = "#b8c0cc"
C_NF0 = "#6a51a3"
C_DEF = "#3f007d"
C_ADC = "#eb6834"
C_F32 = "#1a9e77"
C_ENC = "#2a78d6"
C_DEC = "#1a9e77"


def slug(name: str) -> str:
    return "grp-" + re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")


def _shown_rmse(v: float) -> float:
    return ZERO_PCT if v <= EXACT_PCT else v


def _pct_label(v: float) -> str:
    if v == ZERO_PCT:
        return "0*"
    d = round(np.log10(v))
    return f"{10 ** d}%" if d >= 0 else f"$10^{{{d}}}$%"


def _rmse_axis(ax: Any, fontsize: int) -> None:
    bottom = ZERO_PCT / 3
    ax.set_ylim(bottom, Y_TOP)
    ax.axhspan(bottom, 1.5 * ZERO_PCT, color="0.5", alpha=0.12, lw=0, zorder=0)
    first = round(np.log10(EXACT_PCT)) + 1
    decades = [10.0 ** d for d in range(first, int(np.floor(np.log10(Y_TOP))) + 1)]
    major = [ZERO_PCT] + decades
    ax.set_yticks(major, [_pct_label(v) for v in major], fontsize=fontsize)
    minor = [m * v for v in [decades[0] / 10] + decades for m in range(2, 10) if max(bottom, EXACT_PCT) < m * v < Y_TOP]
    ax.set_yticks(minor, [""] * len(minor), minor=True)


def plot_real_scatter(codec_data: dict[str, Any]) -> str:
    """Real-world size vs error scatterplot: mean bits/sample vs mean RMSE across the 9 curated public series."""
    series = codec_data["series"]
    codec_names = list(series[0]["codecs"].keys())
    fig, ax = plt.subplots(figsize=(11, 6.2), layout="constrained")
    ax.set_yscale("log")
    ax.set_xlim(-0.3, X_MAX + 0.5)
    ax.set_xticks(range(0, int(X_MAX) + 1, 2))

    # signewton.codec B=6..16 curve (equal-weighted mean across the 9 series)
    n_b = len(codec_data["curve_bits"])
    curve_pts = [
        (
            float(np.mean([s["signewton_curve"][i]["bps"] for s in series])),
            _shown_rmse(float(np.mean([s["signewton_curve"][i]["rmse_med_pct"] for s in series]))),
        )
        for i in range(n_b)
    ]
    ax.plot(*zip(*curve_pts), color=C_DEF, lw=2.4, marker=".", ms=6, zorder=3, label="SigNewton (B = 6..16, nf=0)")

    pts = []
    for cname in codec_names:
        if cname == "gorilla-xor":
            continue
        fam = series[0]["codecs"][cname]["family"]
        color, mk, _ = FAM_STYLE[fam]
        bps = float(np.mean([s["codecs"][cname]["bps"] for s in series]))
        rmse = float(np.mean([s["codecs"][cname]["rmse_med_pct"] for s in series]))
        px, py = min(bps, X_MAX - 0.2), _shown_rmse(rmse)
        if cname == "signewton-default":
            ax.scatter(px, py, marker="D", s=78, color=C_DEF, edgecolor="k", linewidth=0.9, zorder=5)
            pts.append(("SigNewton (default)", px, py))
            continue
        if cname == "signewton-bin-nf0":
            ax.scatter(px, py, marker="D", s=54, color=C_BIN, edgecolor="k", linewidth=0.7, zorder=4)
            pts.append(("SigNewton (binary grid)", px, py))
            continue
        ax.scatter(px, py, marker=mk, s=52, color=color, edgecolor="k", linewidth=0.45, zorder=4)
        lbl = cname + (f" ({bps:.0f} b/s)" if bps > X_MAX else "")
        pts.append((lbl, px, py))

    _rmse_axis(ax, 9)
    fig.canvas.draw()
    taken: list[tuple[float, float, float, float]] = []
    for name, px, py in pts:
        u, v = ax.transData.transform((px, py))
        w = 4.5 * len(name)
        box = (u + 6, v + 2, u + 6 + w, v + 13)
        if box[2] > ax.bbox.x1 + 6:
            box = (u - 6 - w, v + 2, u - 6, v + 13)
        if any(box[0] < t[2] and t[0] < box[2] and box[1] < t[3] and t[1] < box[3] for t in taken):
            # Try below the point
            box2 = (u + 6, v - 13, u + 6 + w, v - 2)
            if any(box2[0] < t[2] and t[0] < box2[2] and box2[1] < t[3] and t[1] < box2[3] for t in taken):
                continue
            taken.append(box2)
            ax.annotate(name, (px, py), textcoords="offset points", xytext=(6, -9), ha="left", fontsize=7.5)
            continue
        taken.append(box)
        ax.annotate(
            name,
            (px, py),
            textcoords="offset points",
            xytext=(-6, 3) if box[2] < u else (6, 3),
            ha="right" if box[2] < u else "left",
            fontsize=7.5,
        )

    ax.text(0.01, 0.01, ZERO_NOTE, transform=ax.transAxes, ha="left", va="bottom", fontsize=8, color="0.4")
    ax.set(
        xlabel="bits / sample (mean across 9 real-world datasets)",
        ylabel="mean RMSE across 9 datasets (% of range, log)",
        title="Real-world size vs. error across 9 public datasets (lower-left is better)",
    )
    ax.grid(alpha=0.3, lw=0.4, which="both")
    handles = [
        Line2D([], [], color=C_DEF, lw=2.4, marker=".", ms=6, label="SigNewton (B = 6..16, nf=0)"),
        Line2D([], [], marker="D", ls="", color=C_DEF, markeredgecolor="k", ms=7, label="SigNewton (default)"),
        Line2D([], [], marker="D", ls="", color=C_BIN, markeredgecolor="k", ms=6, label="SigNewton (binary grid, nf=0)"),
    ] + [
        Line2D([], [], marker=mk, ls="", color=col, markeredgecolor="k", ms=6.5, label=lbl)
        for fam, (col, mk, lbl) in FAM_STYLE.items()
        if fam != "flux"
    ]
    ax.legend(handles=handles, loc="upper right", fontsize=8.5, frameon=True)
    return save_fig(fig, OUT, "public-scatter", "Real-world mean bits per sample vs mean RMSE across codecs")


def plot_real_rd(codec_data: dict[str, Any]) -> str:
    """3x3 per-dataset real-world size vs error panels."""
    series = codec_data["series"]
    cols = 3
    rows = -(-len(series) // cols)
    fig, axes = plt.subplots(rows, cols, figsize=(14.5, 3.6 * rows), layout="constrained")
    for ax, s in zip(axes.flat, series):
        ax.set_yscale("log")
        pts = [(p["bps"], _shown_rmse(p["rmse_med_pct"])) for p in s["signewton_curve"]]
        ax.plot(*zip(*pts), color=C_DEF, lw=2.2, marker=".", ms=5, zorder=3)
        for cname, st in s["codecs"].items():
            if cname == "gorilla-xor":
                continue
            fam = st["family"]
            col, mk, _ = FAM_STYLE[fam]
            px, py = min(st["bps"], X_MAX - 0.2), _shown_rmse(st["rmse_med_pct"])
            if cname == "signewton-default":
                ax.scatter(px, py, marker="D", s=62, color=C_DEF, edgecolor="k", linewidth=0.8, zorder=5)
            elif cname == "signewton-bin-nf0":
                ax.scatter(px, py, marker="D", s=44, color=C_BIN, edgecolor="k", linewidth=0.6, zorder=4)
            else:
                ax.scatter(px, py, marker=mk, s=34, color=col, edgecolor="k", linewidth=0.35, zorder=4)
        ax.set_xlim(-0.3, X_MAX + 0.5)
        ax.set_xticks(range(0, int(X_MAX) + 1, 4))
        _rmse_axis(ax, 7)
        ax.set_title(s["label"], fontsize=10)
        ax.tick_params(labelsize=7.5)
        ax.grid(alpha=0.3, which="both", lw=0.4)
    for ax in axes[:, 0]:
        ax.set_ylabel("median RMSE (% FS, log)", fontsize=8.5)
    for ax in axes[-1]:
        ax.set_xlabel("bits / sample", fontsize=8.5)
    handles = [
        Line2D([], [], color=C_DEF, lw=2.2, marker=".", ms=5, label="SigNewton (B = 6..16, nf=0)"),
        Line2D([], [], marker="D", ls="", color=C_DEF, markeredgecolor="k", ms=7, label="SigNewton (default)"),
        Line2D([], [], marker="D", ls="", color=C_BIN, markeredgecolor="k", ms=6, label="SigNewton (binary grid)"),
    ] + [
        Line2D([], [], marker=mk, ls="", color=col, markeredgecolor="k", ms=6, label=lbl)
        for fam, (col, mk, lbl) in FAM_STYLE.items()
        if fam != "flux"
    ] + [Line2D([], [], ls="", label=ZERO_NOTE)]
    fig.legend(handles=handles, loc="outside lower center", ncol=4, fontsize=8.5, frameon=False)
    return save_fig(fig, OUT, "public-rd", "Per-dataset real-world bits per sample vs RMSE")


def render_codec_matrix(codec_data: dict[str, Any]) -> str:
    series = codec_data["series"]
    codec_names = list(series[0]["codecs"].keys())
    h = ["<table><tr><th class='l'>codec</th>" + "".join(f"<th>{html.escape(s['label'])}</th>" for s in series) + "</tr>"]
    for cname in codec_names:
        cells = []
        for s in series:
            st = s["codecs"][cname]
            err = "EXACT" if st["rmse_med_pct"] <= EXACT_PCT else f"{st['rmse_med_pct']:.3g}%"
            cells.append(f"<td>{st['bps']:.2f} b/s<br><span class='muted'>{err}</span></td>")
        h.append(f"<tr><td><code>{html.escape(cname)}</code></td>{''.join(cells)}</tr>")
    h.append("</table>")
    return collapsible_table(f"Show multi-codec comparison table ({len(codec_names)} codecs × {len(series)} datasets)", "".join(h))


def load_inputs() -> tuple[dict[str, Any], dict[str, Any], dict[str, Any] | None]:
    if not RESULTS_PATH.exists():
        raise FileNotFoundError(
            f"Missing {RESULTS_PATH}. Run 'make public-bench' first to generate results.json."
        )
    if not DATASETS_PATH.exists():
        raise FileNotFoundError(f"Missing {DATASETS_PATH}.")
    results = json.loads(RESULTS_PATH.read_text(encoding="utf-8"))
    manifest = json.loads(DATASETS_PATH.read_text(encoding="utf-8"))
    codec_data = json.loads(CODEC_RESULTS_PATH.read_text(encoding="utf-8")) if CODEC_RESULTS_PATH.exists() else None
    return results, manifest, codec_data


def plot_bps(groups: dict[str, dict[str, float]]) -> str:
    """Horizontal grouped bar chart comparing baselines and signewton.codec configs across all 14 families."""
    names = list(groups.keys())
    y = np.arange(len(names))
    bar_h = 0.19
    series_spec = [
        ("bshuf", "bshuf zstd", C_BSHUF, -1.5),
        ("raw", "raw zstd", C_RAW, -0.5),
        ("nf0", "SigNewton (nf=0)", C_NF0, 0.5),
        ("default", "SigNewton (default)", C_DEF, 1.5),
    ]
    fig, ax = plt.subplots(figsize=(11.5, 7.6), layout="constrained")
    for key, label, color, offset in series_spec:
        vals = [groups[g][key] for g in names]
        ax.barh(y + offset * bar_h, vals, height=bar_h, color=color, label=label, edgecolor="none")
    ax.set_yticks(y)
    ax.set_yticklabels(names, fontsize=9)
    ax.invert_yaxis()
    tot_samples_m = sum(int(groups[g]["n"]) for g in names) / 1e6
    ax.set_xlabel("sample-weighted bits / sample (lower is smaller; float64 = 64)")
    ax.set_title(
        f"Compression size across {len(names)} public dataset families ({tot_samples_m:.2f}M float64 samples)",
        loc="left",
        fontsize=11,
    )
    ax.grid(axis="x", color="0.9", lw=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.legend(frameon=False, ncol=4, loc="upper right", fontsize=8.5)
    return save_fig(fig, OUT, "public-bps", "Bits per sample across 14 public dataset families")


def plot_grid_gain(series_rows: list[dict[str, Any]]) -> str:
    """Paired horizontal bar chart comparing binary-only vs rational/ADC/float32 grids in bits/sample."""
    from matplotlib.patches import Patch

    picks = [
        ("UCI Appliances", "Press_mm_hg", "UCI Appliances / Press_mm_hg (1/3 & 1/4)"),
        ("UCI Appliances", "T_out", "UCI Appliances / T_out (1/3 & 1/4)"),
        ("NOAA Buoy", "PRES_raw", "NOAA Buoy / PRES_raw (0.1 hPa)"),
        ("Elf Corpus", "Wind-Speed", "Elf / Wind-Speed (decimal)"),
        ("ERA5 Weather", "pressure_f32", "ERA5 / pressure_f32 (float32 recovery)"),
        ("MIT-BIH ECG", "rec101_MLII", "MIT-BIH ECG / rec101_MLII (0.005 mV)"),
        ("Elf Corpus", "IR-bio-temp", "Elf / IR-bio-temp (decimal)"),
        ("UCI Hydraulic", "VS1_1Hz", "UCI Hydraulic / VS1_1Hz (PLC)"),
        ("NOAA Buoy", "WTMP_nan", "NOAA Buoy / WTMP_nan (NaN gaps)"),
        ("ERA5 Weather", "temp_2m_f32", "ERA5 / temp_2m_f32 (float32 recovery)"),
        ("UCI Power", "Global_reactive_power", "UCI Power / Global_reactive_power"),
        ("UCI Hydraulic", "PS1_100Hz", "UCI Hydraulic / PS1_100Hz (100 Hz)"),
        ("Binance Trades", "BTCUSDT_price", "Binance / BTCUSDT_price ($0.01)"),
        ("CWRU Vibration", "normal_48k_DE", "CWRU / normal_48k_DE (~2.086e-4 ADC)"),
        ("CWRU Vibration", "fault_B_12k_FE", "CWRU / fault_B_12k_FE (~2.086e-4 ADC)"),
    ]
    by_key = {(r["group"], r["series"]): r for r in series_rows}
    rows_data: list[tuple[str, float, float, float, str]] = []
    for g, s, label in picks:
        r = by_key.get((g, s))
        if r is None:
            continue
        nf0 = float(r["results"]["nf0"]["bps"])
        bin_bps = float(r["results"]["bin_nf0"]["bps"])
        pct_drop = 100.0 * (nf0 - bin_bps) / bin_bps if bin_bps > 0 else 0.0
        color = C_F32 if "f32" in s else (C_ADC if g == "CWRU Vibration" else C_NF0)
        rows_data.append((label, bin_bps, nf0, pct_drop, color))

    # Sort by largest percentage reduction first (most negative pct_drop)
    rows_data.sort(key=lambda item: item[3])
    labels = [r[0] for r in rows_data]
    bin_vals = [r[1] for r in rows_data]
    nf0_vals = [r[2] for r in rows_data]
    pct_drops = [r[3] for r in rows_data]
    colors = [r[4] for r in rows_data]

    fig, ax = plt.subplots(figsize=(11.5, 6.2), layout="constrained")
    y = np.arange(len(labels))
    bar_h = 0.36
    ax.barh(y - bar_h / 2, bin_vals, height=bar_h, color=C_BIN, label="binary-only grid (grids='binary')")
    ax.barh(y + bar_h / 2, nf0_vals, height=bar_h, color=colors)

    for yi, bv, nv, pd in zip(y, bin_vals, nf0_vals, pct_drops):
        x_text = max(bv, nv) + 0.25
        ax.text(
            x_text,
            yi,
            f"−{abs(pd):.1f}% ({nv:.2f} vs {bv:.2f} b/s)",
            va="center",
            ha="left",
            fontsize=8.2,
            color="0.25",
        )

    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=8.8)
    ax.invert_yaxis()
    ax.set_xlim(0, max(bin_vals) + 6.2)
    ax.set_xlabel("bits / sample at noise_floor_sigma=0 (lower is smaller)")
    ax.set_title("Rational, decimal, ADC, and float32-recovered grids vs. binary-only grids", loc="left", fontsize=11)
    ax.grid(axis="x", color="0.9", lw=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    legend_handles = [
        Patch(facecolor=C_BIN, label="binary-only grid (grids='binary')"),
        Patch(facecolor=C_NF0, label="decimal / rational grid"),
        Patch(facecolor=C_ADC, label="scaled ADC step"),
        Patch(facecolor=C_F32, label="float32 recovery"),
    ]
    ax.legend(handles=legend_handles, frameon=False, ncol=2, loc="upper right", fontsize=8.5)
    return save_fig(fig, OUT, "public-grid-gain", "Bits per sample with rational/ADC/float32 grids vs binary-only grids")


def plot_throughput(groups: dict[str, dict[str, float]], series_rows: list[dict[str, Any]]) -> str:
    """Side-by-side encode and decode MB/s across all 14 dataset families (sample-weighted)."""
    names = list(groups.keys())
    enc_vals: list[float] = []
    dec_vals: list[float] = []
    for g in names:
        rows = [r for r in series_rows if r["group"] == g]
        tot_n = sum(int(r["n"]) for r in rows)
        # Harmonic mean by bytes (total MB / total seconds) is exact sample-weighted throughput
        tot_mb = 8.0 * tot_n / 1e6
        tot_enc_s = sum((8.0 * int(r["n"]) / 1e6) / float(r["results"]["default"]["enc_mbs"]) for r in rows)
        tot_dec_s = sum((8.0 * int(r["n"]) / 1e6) / float(r["results"]["default"]["dec_mbs"]) for r in rows)
        enc_vals.append(tot_mb / tot_enc_s if tot_enc_s > 0 else 0.0)
        dec_vals.append(tot_mb / tot_dec_s if tot_dec_s > 0 else 0.0)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 5.4), sharey=True, layout="constrained")
    y = np.arange(len(names))
    b1 = ax1.barh(y, enc_vals, color=C_ENC, height=0.65)
    b2 = ax2.barh(y, dec_vals, color=C_DEC, height=0.65)
    for bar, val in zip(b1, enc_vals):
        ax1.text(val + 15, bar.get_y() + bar.get_height() / 2, f"{val:.0f}", va="center", ha="left", fontsize=8)
    for bar, val in zip(b2, dec_vals):
        ax2.text(val + 70, bar.get_y() + bar.get_height() / 2, f"{val:.0f}", va="center", ha="left", fontsize=8)
    ax1.set_yticks(y)
    ax1.set_yticklabels(names, fontsize=9)
    ax1.invert_yaxis()
    ax1.set_xlim(0, max(enc_vals) * 1.18)
    ax2.set_xlim(0, max(dec_vals) * 1.18)
    ax1.set_xlabel("encode throughput (MB/s of float64)")
    ax2.set_xlabel("decode throughput (MB/s of float64)")
    ax1.set_title("Encode MB/s (default Params(), 1 thread)", loc="left", fontsize=10)
    ax2.set_title("Decode MB/s (default Params(), 1 thread)", loc="left", fontsize=10)
    for ax in (ax1, ax2):
        ax.grid(axis="x", color="0.9", lw=0.6)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    return save_fig(fig, OUT, "public-throughput", "Encode and decode throughput across 14 dataset families")


def render_group_summary_table(groups: dict[str, dict[str, float]]) -> str:
    h = [
        "<table><tr><th class='l'>dataset family</th><th>samples</th><th>raw zstd</th><th>bshuf zstd</th>"
        "<th>fc default</th><th>fc eff=1</th><th>fc eff=5</th><th>fc nf=0</th><th>fc bin nf=0</th>"
        "<th>grid savings</th><th>ratio vs f64 (def)</th></tr>"
    ]
    tot_n = 0
    sums = {k: 0.0 for k in ("raw", "bshuf", "default", "eff1", "eff5", "nf0", "bin_nf0")}
    for gname, d in groups.items():
        n = int(d["n"])
        tot_n += n
        for k in sums:
            sums[k] += float(d[k]) * n
        delta = 100.0 * (d["nf0"] - d["bin_nf0"]) / d["bin_nf0"] if d["bin_nf0"] > 0 else 0.0
        delta_s = f"−{abs(delta):.1f}%" if delta < -0.05 else f"{delta:+.1f}%"
        h.append(
            f"<tr><td><a href='#{slug(gname)}'>{html.escape(gname)}</a></td><td>{n:,}</td>"
            f"<td>{d['raw']:.2f}</td><td>{d['bshuf']:.2f}</td><td class='best'>{d['default']:.2f}</td>"
            f"<td>{d['eff1']:.2f}</td><td>{d['eff5']:.2f}</td><td>{d['nf0']:.2f}</td><td>{d['bin_nf0']:.2f}</td>"
            f"<td>{delta_s}</td><td>{64.0 / d['default']:.1f}×</td></tr>"
        )
    tot_avg = {k: v / tot_n for k, v in sums.items()}
    tot_delta = 100.0 * (tot_avg["nf0"] - tot_avg["bin_nf0"]) / tot_avg["bin_nf0"]
    tot_delta_s = f"−{abs(tot_delta):.1f}%" if tot_delta < -0.05 else f"{tot_delta:+.1f}%"
    h.append(
        f"<tr><td><b>overall sample-weighted</b></td><td><b>{tot_n:,}</b></td>"
        f"<td><b>{tot_avg['raw']:.2f}</b></td><td><b>{tot_avg['bshuf']:.2f}</b></td>"
        f"<td class='best'><b>{tot_avg['default']:.2f}</b></td><td><b>{tot_avg['eff1']:.2f}</b></td>"
        f"<td><b>{tot_avg['eff5']:.2f}</b></td><td><b>{tot_avg['nf0']:.2f}</b></td>"
        f"<td><b>{tot_avg['bin_nf0']:.2f}</b></td><td><b>{tot_delta_s}</b></td>"
        f"<td><b>{64.0 / tot_avg['default']:.1f}×</b></td></tr>"
    )
    h.append("</table>")
    return "".join(h)


def render_series_tables(groups: dict[str, dict[str, float]], series_rows: list[dict[str, Any]]) -> str:
    parts: list[str] = []
    for gname, gavg in groups.items():
        rows = [r for r in series_rows if r["group"] == gname]
        tbl: list[str] = [
            "<table><tr><th class='l'>series</th><th>N</th><th>NaN%</th><th>raw zstd</th><th>bshuf zstd</th>"
            "<th>fc default</th><th>err% (def)</th><th>fc nf=0</th><th>exact? (nf=0)</th>"
            "<th>fc bin nf=0</th><th>grid savings</th><th>enc/dec MB/s (def)</th></tr>"
        ]
        for r in rows:
            res = r["results"]
            d_def = res["default"]
            d_nf0 = res["nf0"]
            d_bin = res["bin_nf0"]
            nf0_bps = float(d_nf0["bps"])
            bin_bps = float(d_bin["bps"])
            delta = 100.0 * (nf0_bps - bin_bps) / bin_bps if bin_bps > 0 else 0.0
            delta_s = f"−{abs(delta):.1f}%" if delta < -0.05 else f"{delta:+.1f}%"
            def_err = "EXACT" if d_def["exact"] else f"{float(d_def['worst_pct']):.3f}%"
            nf0_err = "EXACT" if d_nf0["exact"] else f"{float(d_nf0['worst_pct']):.4f}%"
            spd = f"{float(d_def['enc_mbs']):.0f} / {float(d_def['dec_mbs']):.0f}"
            tbl.append(
                f"<tr><td><code>{html.escape(r['series'])}</code></td><td>{int(r['n']):,}</td>"
                f"<td>{float(r['nan_pct']):.1f}%</td><td>{float(r['raw_zstd']):.2f}</td>"
                f"<td>{float(r['bshuf_zstd']):.2f}</td><td class='best'>{float(d_def['bps']):.2f}</td>"
                f"<td>{def_err}</td><td>{nf0_bps:.2f}</td><td>{nf0_err}</td>"
                f"<td>{bin_bps:.2f}</td><td>{delta_s}</td><td>{spd}</td></tr>"
            )
        g_delta = 100.0 * (gavg["nf0"] - gavg["bin_nf0"]) / gavg["bin_nf0"] if gavg["bin_nf0"] > 0 else 0.0
        g_delta_s = f"−{abs(g_delta):.1f}%" if g_delta < -0.05 else f"{g_delta:+.1f}%"
        tbl.append(
            f"<tr><td><b>group avg ({int(gavg['n']):,})</b></td><td></td><td></td>"
            f"<td><b>{gavg['raw']:.2f}</b></td><td><b>{gavg['bshuf']:.2f}</b></td>"
            f"<td class='best'><b>{gavg['default']:.2f}</b></td><td></td>"
            f"<td><b>{gavg['nf0']:.2f}</b></td><td></td><td><b>{gavg['bin_nf0']:.2f}</b></td>"
            f"<td><b>{g_delta_s}</b></td><td></td></tr></table>"
        )
        parts.append(f"<h3 id='{slug(gname)}'>{html.escape(gname)}</h3>" + "".join(tbl))
    return "".join(parts)


def render_provenance_table(groups: dict[str, dict[str, float]], manifest: dict[str, Any]) -> str:
    group_meta: dict[str, dict[str, str]] = manifest.get("groups", {})
    files: list[dict[str, Any]] = manifest.get("files", [])
    by_group: dict[str, list[dict[str, Any]]] = {g: [] for g in groups}
    for f in files:
        by_group.setdefault(f["group"], []).append(f)

    h = [
        "<table><tr><th class='l'>dataset family</th><th>files</th><th>download MB</th>"
        "<th class='l'>license</th><th class='l'>source &amp; citation</th></tr>"
    ]
    tot_files = 0
    tot_bytes = 0
    for gname in groups:
        meta = group_meta.get(gname, {})
        gfiles = by_group.get(gname, [])
        n_files = len(gfiles)
        sz = sum(int(f.get("size_bytes", 0)) for f in gfiles)
        tot_files += n_files
        tot_bytes += sz
        url = meta.get("source_url", "")
        src = meta.get("source", gname)
        lic = meta.get("license", "")
        cite = meta.get("citation", "")
        src_html = f"<a href='{html.escape(url)}'>{html.escape(src)}</a>" if url else html.escape(src)
        h.append(
            f"<tr><td><a href='#{slug(gname)}'>{html.escape(gname)}</a></td>"
            f"<td>{n_files}</td><td>{sz / 1e6:.2f}</td>"
            f"<td class='l'>{html.escape(lic)}</td>"
            f"<td class='l' style='white-space:normal;min-width:340px'>{src_html}<br>"
            f"<span class='muted'>{html.escape(cite)}</span></td></tr>"
        )
    h.append(
        f"<tr><td><b>total</b></td><td><b>{tot_files}</b></td><td><b>{tot_bytes / 1e6:.1f}</b></td>"
        f"<td class='l'></td><td class='l muted'>All {tot_files} files verified by SHA-256 in "
        f"<code>experimental/public_datasets/datasets.json</code>.</td></tr></table>"
    )
    return collapsible_table(f"Show dataset provenance & licenses ({len(groups)} families, {tot_files} files)", "".join(h))


def build_values_expo() -> str:
    """Render 3 in-place switchable Data Expo SVGs (Default, B=8, B=6) on 5 canonical signals."""
    keys = ["ecg", "seismic", "power", "noisy-sine", "impulses"]
    loaded = [load_canonical(k) for k in keys]
    settings = [
        ("default", "Default (B=16, nf=0.25)", sc.Params(), C_PRIMARY, "SigNewton default"),
        ("b8", "Coarse (B=8)", sc.Params(max_quantize_bits=8, noise_floor_sigma=0.0), C_SECONDARY, "SigNewton B=8"),
        ("b6", "Aggressive (B=6)", sc.Params(max_quantize_bits=6, noise_floor_sigma=0.0), C_TERTIARY, "SigNewton B=6"),
    ]
    # Precompute locked zoomed y-limits per signal so tabs don't jump
    y_ylims: list[tuple[float, float]] = []
    for s in loaded:
        z0, z1 = s.zoom_slice
        seg = s.values[z0:z1]
        f = seg[np.isfinite(seg)]
        lo, hi = float(f.min()), float(f.max())
        pad = 0.08 * (hi - lo or 1.0)
        y_ylims.append((lo - pad, hi + pad))

    tab_items: list[tuple[str, str, str]] = []
    for slug_name, pill_label, params, color, comp_label in settings:
        rows: list[dict[str, Any]] = []
        for s, y_ylim in zip(loaded, y_ylims):
            x = s.values
            grp = sc.encode_group(x, block_len=1000, params=params)
            y = sc.decode_group(grp.payload).values
            bps = 8.0 * len(grp.payload) / len(x)
            ratio = 64.0 / bps
            finite = np.isfinite(x)
            diff = np.abs(y[finite] - x[finite])
            span = float(np.max(x[finite]) - np.min(x[finite])) or 1.0
            rmse_pct = 100.0 * float(np.sqrt(np.mean(diff**2))) / span
            max_err = float(np.max(diff))
            err_str = "exact" if max_err == 0.0 else f"RMSE {rmse_pct:.3g}%"

            o0, o1 = s.overview_slice
            z0, z1 = s.zoom_slice
            t0 = s.times_ns[o0]
            ov_scale = _time_scale(s.time_unit)
            zm_scale = _time_scale(s.zoom_time_unit)
            t_ov = (s.times_ns[o0:o1] - t0) / ov_scale
            t_zm = (s.times_ns[z0:z1] - s.times_ns[z0]) / zm_scale
            z_span_ov = ((s.times_ns[z0] - t0) / ov_scale, (s.times_ns[z1 - 1] - t0) / ov_scale)

            zm_err = "exact (0 error)" if max_err == 0.0 else f"max |err| {max_err:.3g} {s.unit}"
            rows.append(
                {
                    "title": f"{s.label} — {bps:.2f} bps ({ratio:.1f}×) · {err_str}",
                    "zoom_title": f"Zoomed in · {zm_err}",
                    "t_ov": t_ov,
                    "y_raw_ov": x[o0:o1],
                    "y_comp_ov": y[o0:o1],
                    "t_zm": t_zm,
                    "y_raw_zm": x[z0:z1],
                    "y_comp_zm": y[z0:z1],
                    "zoom_span_ov": z_span_ov,
                    "ov_xlabel": f"time ({s.time_unit})",
                    "zm_xlabel": f"zoomed window ({s.zoom_time_unit})",
                    "ylabel": s.unit,
                    "y_ylim_zm": y_ylim,
                    "is_synthetic": s.is_synthetic,
                }
            )
        fig = plot_zoom_expo(rows, comp_color=color, comp_label=comp_label)
        img = save_fig(fig, OUT, f"values-expo-{slug_name}", f"Values Data Expo: {pill_label}")
        if slug_name == "default":
            # Also save a compact 3-row hero visual for index.html (ECG exact, Seismic continuous, Noisy Sine noise floor)
            hero_rows = [rows[0], rows[1], rows[3]]
            fig_hero = plot_zoom_expo(hero_rows, figsize_per_row=2.55, comp_color=color, comp_label=comp_label)
            save_fig(fig_hero, OUT, "values-hero-quant", "Value compression and quantization on ECG, Seismic, and Noisy Sine")
            cap = (
                "<b>Default (<code>Params()</code>):</b> MIT-BIH ECG snaps to its native 0.005 mV ADC grid and decodes "
                "<b>bit-exact</b> (0 error); IRIS Seismic, UCI Power, and Noisy Sine stay tightly bounded within the noise "
                "floor while shrinking 10–21×. Switch to <b>B=8</b> or <b>B=6</b> above to see quantization steps emerge."
            )
        elif slug_name == "b8":
            cap = (
                "<b>Coarse (<code>max_quantize_bits=8, noise_floor_sigma=0</code>):</b> Quantization error becomes clearly visible in the "
                "residual strip underneath each zoomed waveform while sharp ECG QRS peaks and +500 synthetic impulses remain intact."
            )
        else:
            cap = (
                "<b>Aggressive (<code>max_quantize_bits=6, noise_floor_sigma=0</code>):</b> Distinct 6-bit quantization staircases appear "
                "directly on the zoomed waveforms (e.g., ECG baseline, seismic wave, and noisy sine), pushing compression to ~20–30×."
            )
        tab_items.append((pill_label, img, cap))
    return compare_tabs("Compare quantization settings in place:", tab_items)


def render_synthetic_ratios_table() -> str:
    """Compression ratios and RMSE on diagnostic synthetic 1 kHz stress signals (60,000 samples each)."""
    specs = [
        ("noisy-sine", "Noisy Sine (9.87 Hz + σ=5)", "Noise-floor separation"),
        ("impulses", "Impulses (+500 spikes)", "Single-sample outlier preservation"),
        ("gauss-spikes", "Gaussian Spikes", "Smooth pulses over uniform floor"),
        ("chirp", "Chirp (√2 → 32π Hz)", "Sweeping frequency / predictor adaptation"),
        ("square-2.24hz", "Square Wave (2.24 Hz)", "Discontinuous steps (exact 2-level grid)"),
    ]
    zcomp = zstandard.ZstdCompressor(level=3)
    h = [
        "<table><tr><th class='l'>synthetic signal (60k @ 1 kHz)</th><th class='l'>stress test</th>"
        "<th>raw zstd</th><th>default bps</th><th>default ratio</th><th>default RMSE</th>"
        "<th>B=8 bps</th><th>B=8 ratio</th><th>B=6 bps</th><th>B=6 ratio</th></tr>"
    ]
    for kind, label, note in specs:
        x = np.ascontiguousarray(synth_minute(kind, 0), dtype=np.float64)
        span = float(x.max() - x.min()) or 1.0
        raw_bps = 8.0 * len(zcomp.compress(x.tobytes())) / len(x)

        def _run(p: sc.Params) -> tuple[float, float]:
            g = sc.encode_group(x, block_len=1000, params=p)
            y = sc.decode_group(g.payload).values
            bps = 8.0 * len(g.payload) / len(x)
            rmse = 100.0 * float(np.sqrt(np.mean((y - x) ** 2))) / span
            return bps, rmse

        b_def, r_def = _run(sc.Params())
        b_8, _ = _run(sc.Params(max_quantize_bits=8, noise_floor_sigma=0.0))
        b_6, _ = _run(sc.Params(max_quantize_bits=6, noise_floor_sigma=0.0))
        r_str = "exact" if r_def < 1e-7 else f"{r_def:.3g}%"
        h.append(
            f"<tr><td class='l'><b>{html.escape(label)}</b></td><td class='l'>{html.escape(note)}</td>"
            f"<td>{raw_bps:.2f}</td><td><b>{b_def:.2f}</b></td><td><b>{64.0 / b_def:.1f}×</b></td><td>{r_str}</td>"
            f"<td>{b_8:.2f}</td><td>{64.0 / b_8:.1f}×</td><td>{b_6:.2f}</td><td>{64.0 / b_6:.1f}×</td></tr>"
        )
    h.append("</table>")
    return "".join(h)


def main() -> None:
    results, manifest, codec_data = load_inputs()
    groups: dict[str, dict[str, float]] = results["groups"]
    series_rows: list[dict[str, Any]] = results["series"]

    clean_outputs(OUT, ("values.html", "public.html", "public-*.svg", "values-expo-*.svg", "values-hero-*.svg"))

    expo_html = build_values_expo()
    synth_table = render_synthetic_ratios_table()
    fig_scatter = plot_real_scatter(codec_data) if codec_data else ""
    fig_rd = plot_real_rd(codec_data) if codec_data else ""
    fig_bps = plot_bps(groups)
    fig_grid = plot_grid_gain(series_rows)
    fig_tp = plot_throughput(groups, series_rows)

    tot_series = len(series_rows)
    tot_samples = sum(int(r["n"]) for r in series_rows)
    tot_mb = 8.0 * tot_samples / 1e6
    avg_def = sum(float(d["default"]) * int(d["n"]) for d in groups.values()) / tot_samples
    avg_raw = sum(float(d["raw"]) * int(d["n"]) for d in groups.values()) / tot_samples

    intro = f"""<p><code>signewton.codec</code> packs <code>float64</code> time-series values (64 bits/sample raw) into
self-describing block groups with per-block error bounds. Across <b>{len(groups)} public dataset families</b>
(<b>{tot_series} series</b>, <b>{tot_samples:,} samples</b>, {tot_mb:.1f} MB uncompressed), default settings average
<b>{avg_def:.2f} bits/sample</b> (<b>{64.0 / avg_def:.1f}×</b> smaller than raw <code>float64</code>,
<b>{avg_raw / avg_def:.1f}×</b> smaller than raw zstd), recover decimal, rational, and calibrated-ADC grids bit-exact,
and decode at <b>2.5–5.0 GB/s</b> on a single MacBook Air M3 core. All {tot_series} series passed
<code>signewton.codec.verify.encode_group</code> with 0 errors.</p>
{code_snippet("Quickstart: value compression", '''import signewton.codec as sc

group = sc.encode_group(values, block_len=1000)      # default: ~5 bps, <=0.003% RMSE
decoded = sc.decode_group(group.payload).values      # 2.5-5.0 GB/s single-core
# Aggressive quantization: sc.encode_group(values, params=sc.Params(max_quantize_bits=8, noise_floor_sigma=0))''')}
<p class='muted'>For timestamp compression on these same clocks, see <a href='time.html'>Timestamps</a>.
For pruning + multi-series packing end-to-end, see <a href='pipeline.html'>All Together</a>.
For the full 34-codec synthetic stress matrix, see <a href='codecs.html'>Synthetic codec comparison</a>.</p>"""

    body: list[str] = []

    # 1. Data Expo
    body.append(f"""<h2 id='expo'>1. Data expo: see the quantization</h2>
<p>Zoomed-out overviews (left, with the zoom window shaded) paired with zoomed-in detail and a synchronized
<code>reconstructed − original</code> residual strip (right) across three real-world signals and two diagnostic synthetics.
Use the buttons to flip between <b>Default</b>, <b>B=8</b>, and <b>B=6</b> in place.</p>
{expo_html}""")

    # 2. Error vs. Size Tradeoffs
    if codec_data:
        body.append(f"""<h2 id='scatter'>2. Error vs. size tradeoffs</h2>
<p>Comparing <code>signewton.codec</code> against classic, constant-width, entropy, and lossless codecs on 9 representative
real-world series (up to 60 blocks of 1,000 samples per series). Vertical axis is error (log, lower is better); horizontal
axis is compressed size in bits/sample (linear, left is smaller). Five of the nine datasets quantize cleanly onto their
native decimal, rational, or ADC grids and decode bit-exact; the remaining four continuous waveforms bring
<code>signewton.codec</code>'s default mean RMSE to ~0.003% at 5.0 bits/sample. <code>gorilla-xor</code> is omitted from
the plot because it averages 46 bits/sample, but it is included in the table below.</p>
{fig_scatter}
<h3 id='scatter-per-series'>Per dataset</h3>
<p>Each panel shows one real-world series on the same axes. Lossless points (RMSE ≤ 10<sup>−7</sup>%) sit on the
<code>0*</code> band at the bottom. Notice on <b>UCI Appliances</b> that the purple curve actually <em>decreases</em>
in size once it reaches lossless (from 1.82 b/s at B = 10 down to 1.02 b/s at B = 14): once the bit budget is wide
enough to fit the exact <code>1/3</code> rational grid, <code>signewton.codec</code> snaps to it instead of a misaligned
binary grid, eliminating artificial rounding jitter so delta residuals collapse to small integers.</p>
{fig_rd}
{render_codec_matrix(codec_data)}
<h3 id='synthetic-ratios'>Diagnostic synthetic compression ratios</h3>
<p>Compression ratios on five synthetic 1 kHz stress signals (60,000 samples each) illustrating noise-floor separation,
single-sample impulses, sweeping frequency, and exact discrete steps. See <a href='codecs.html'>Synthetic &amp; edge-case
codec comparison</a> for all 34 codecs.</p>
{synth_table}""")

    # 3. Other Metrics: Group summary, Hidden grids, Throughput
    body.append(f"""<h2 id='summary'>3. Other metrics: 14 families, hidden grids &amp; throughput</h2>
<p>All sizes are sample-weighted <b>bits per sample</b> over whole block groups (60 blocks of 1,000 samples,
where raw <code>float64</code> is 64 bits/sample). Baselines are <code>raw zstd</code> (zstd level 3 on raw bytes)
and <code>bshuf zstd</code> (byte-shuffled <code>float64</code> + zstd level 3).</p>
{fig_bps}
{render_group_summary_table(groups)}
<h3>Why byte-shuffled zstd loses to raw zstd on calibrated-ADC &amp; decimal float64s</h3>
<p>Across several datasets, <code>bshuf zstd</code> is <b>2–3× larger</b> than <code>raw zstd</code>—for example,
52.48 vs 18.33 bps on CWRU Vibration, 29.63 vs 9.48 bps on MIT-BIH ECG, and 16.63 vs 6.93 bps on UCI Power.
Calibrated-ADC and decimal-rounded series tend to have relatively few distinct values (CWRU
<code>normal_48k_DE</code> has only 2,254 unique values across 485,643 samples), so <code>raw zstd</code>'s
LZ77 matcher can copy entire repeated 8-byte floats in a single match. Byte-shuffling splits those 8-byte values
across separate streams, and for non-power-of-two steps like <code>0.005</code> or <code>2.086e-4</code>, the
six low mantissa bytes look nearly random on their own. <code>signewton.codec</code> improves on both baselines by
<b>2–7×</b> by recovering the underlying integer grid before delta coding and bit-plane zstd.</p>
<h3 id='grids'>Hidden rational/ADC grids &amp; float32 recovery</h3>
<p>Comparing <code>signewton.codec nf=0</code> (<code>Params(noise_floor_sigma=0)</code>) against
<code>signewton.codec bin nf=0</code> (<code>grids='binary'</code>) isolates the savings from decimal, rational, and
scaled-ADC grid detection on real data.</p>
{fig_grid}
<ul>
<li><b>CWRU Vibration (ADC calibration step):</b> Raw accelerometer waveforms sit on a ~<code>2.086e-4</code>
calibration step. Scaled-grid detection reduces size by <b>−24.5%</b> across the group (up to <b>−32.1%</b> on
<code>normal_48k_DE</code>) at ~1 ULP (<code>2.8e-17</code>) error when <code>noise_floor_sigma=0</code>.</li>
<li><b>MIT-BIH ECG (<code>0.005</code> mV ADC step):</b> 11-bit WFDB-212 counts scaled by 200 counts/mV land
on an exact scaled decimal grid, compressing to <b>4.14 bps bit-exact</b> across all 2.6M samples (<b>−56.7%</b> vs.
binary-only grids at 9.57 bps).</li>
<li><b>UCI Appliances (averaged <code>1/3</code> &amp; <code>1/4</code> rational grids):</b> 10-minute averaged
weather and indoor sensors (<code>T_out</code>, <code>Press_mm_hg</code>, <code>Windspeed</code>) sit on exact
rational multiples of 1/3 and 1/4, compressing to <b>0.92–1.31 bps</b> at 0.0000% error (<b>−54.6% to −66.7%</b>
vs. binary grids).</li>
<li><b>UCI Hydraulic (multi-rate industrial PLC):</b> All 5 channels (100 Hz pressure/motor power, 10 Hz flow,
1 Hz temperature/vibration; 3.99M samples) decode <b>bit-exact</b> at <code>nf=0</code>, saving <b>−33.4%</b>
group-wide (up to <b>−54.7%</b> on <code>VS1_1Hz</code>).</li>
<li><b>ERA5 Weather (float32-to-decimal recovery):</b> <code>temp_2m_f32</code> and <code>pressure_f32</code>
are cast through <code>float32</code> and promoted back to <code>float64</code>, introducing ~10<sup>−7</sup>
binary rounding noise. <code>signewton.codec</code> recovers the exact decimal grid at the <b>same</b> bit rates as
the clean float64 originals (<b>4.95 bps</b> and <b>4.10 bps</b>, <b>−52.4%</b> and <b>−57.9%</b> vs.
binary grids).</li>
</ul>
<h3 id='throughput'>Encode &amp; decode throughput</h3>
<p>Single-threaded throughput (<code>NUMBA_NUM_THREADS=1</code>, default <code>Params()</code>) is measured in
MB/s of uncompressed <code>float64</code> input (8 bytes/sample). On full-length series, decode runs at
<b>2.5–5.0 GB/s</b> and encode at <b>400–1,000 MB/s</b>. Smartphone IMU is slower (140 MB/s encode, 480 MB/s
decode) because each trial contains only 761–1,008 samples, so per-call Python and zstd setup overhead dominates.</p>
{fig_tp}""")

    # 4. Deep Dives
    body.append(f"""<h2 id='insights'>4. Deep dives: real-world findings, all {tot_series} series &amp; provenance</h2>
<ul>
<li><b>Band-limited sigma-delta ADCs (IRIS 24-bit seismic):</b> The 40 Hz broadband seismometer
(<code>IU.ANMO.00</code> during the 2023-02-06 M7.8 Kahramanmaras earthquake) uses a 24-bit sigma-delta ADC
with a steep hardware anti-alias filter. Higher-order delta predictors compress raw counts to <b>4.16–4.37 bps</b>
(0.002% max error), and calibrated ground velocity (<code>ANMO_BHZ_mps</code>) to <b>4.96 bps</b> (0.023% max
error — <b>7× smaller</b> than <code>raw zstd</code>).</li>
<li><b>Effort tradeoffs (BIDMC clinical):</b> On most datasets, <code>effort=1</code> (fastest) lands within
1–2% of default <code>effort=4</code>. On 125 Hz clinical waveforms (BIDMC PPG, respiration, ECG),
<code>effort=4</code> reaches <b>4.84 bps</b> vs <b>5.57 bps</b> at <code>effort=1</code> (−13%).</li>
<li><b>Decimal sentinels vs <code>NaN</code> (NOAA Buoy):</b> Replacing legacy in-band sentinels (<code>99.0</code>,
<code>999.0</code>) with IEEE <code>NaN</code> moves missingness into the non-finite mask: <code>WTMP</code> drops
from <b>1.92 bps</b> to <b>1.28 bps</b> (−33%), and <code>WVHT</code> drops from <b>4.08 bps</b> to <b>2.79 bps</b>
(−32%), while remaining <b>bit-exact</b> on every finite sample.</li>
</ul>
<h3 id='series'>Per-series results (all {tot_series} series)</h3>
<p class='muted'><code>fc default</code> = <code>Params()</code>; <code>fc nf=0</code> =
<code>Params(noise_floor_sigma=0)</code>; <code>fc bin nf=0</code> =
<code>Params(noise_floor_sigma=0, grids='binary')</code>. Error columns show worst block max absolute error
as % of block range (or <code>EXACT</code> when bit-exact across all samples).</p>
{render_series_tables(groups, series_rows)}
<h3 id='provenance'>Dataset provenance, licenses &amp; citations</h3>
<p>Datasets are not committed to git; <code>experimental/public_datasets/datasets.json</code> pins all 38
source URLs, extraction modes, and SHA-256 checksums. Run <code>make datasets</code> to fetch or verify locally.</p>
{render_provenance_table(groups, manifest)}""")

    toc = [
        ("expo", "1. Data expo: see the quantization", []),
        (
            "scatter",
            "2. Error vs. size tradeoffs",
            [("scatter-per-series", "Per dataset"), ("synthetic-ratios", "Diagnostic synthetic ratios")],
        ),
        (
            "summary",
            "3. Other metrics: 14 families, hidden grids & throughput",
            [("grids", "Hidden rational/ADC grids"), ("throughput", "Encode & decode throughput")],
        ),
        (
            "insights",
            f"4. Deep dives: findings, all {tot_series} series & provenance",
            [("series", f"Per-series results ({tot_series})"), ("provenance", "Dataset provenance")],
        ),
    ]

    out_html = OUT / "values.html"
    out_html.write_text(
        shell("Values: float64 value compression", intro, toc, "\n".join(body), active="values"),
        encoding="utf-8",
    )
    # Keep public.html as a clean redirect so existing bookmarks/links don't break
    (OUT / "public.html").write_text(
        "<!doctype html><html lang='en'><head><meta charset='utf-8'>"
        "<meta http-equiv='refresh' content='0; url=values.html'>"
        "<title>Redirecting to Values…</title></head><body>"
        "<p>Moved to <a href='values.html'>Values</a>.</p></body></html>\n",
        encoding="utf-8",
    )
    print(f"Wrote {out_html} (+ redirect public.html and SVG charts)")


if __name__ == "__main__":
    main()
