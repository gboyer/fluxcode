# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Garry Boyer
"""Shared canonical dataset cast, visual grammar, and Data Expo plotting helpers for all report pages."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import matplotlib.pyplot as plt
import numpy as np

from public_datasets import analyze
from tslab.common.datasets import minute as synth_minute
from tslab.prune.signals import blocks as prune_blocks
from tslab.prune.signals import pyrometer as prune_pyrometer

# ---------------------------------------------------------------------------
# Shared visual grammar (consistent across every page)
# ---------------------------------------------------------------------------

C_RAW = "#9aa0a6"  # light neutral grey: original uncompressed signal
C_PRIMARY = "#4c2a85"  # deep indigo/purple: SigNewton default
C_SECONDARY = "#e06c20"  # warm orange: coarse / aggressive setting
C_TERTIARY = "#138a63"  # teal: guarded / alternative setting
C_SYNTH = "#b5486e"  # rose: diagnostic synthetic stress tests
C_ZOOM_BG = "#efe8fa"  # pale lavender fill for zoom window
C_ZOOM_EDGE = "#7b52ab"  # violet border for zoom window
C_ERR_FILL = "#f6d8c3"  # soft tint for residual / error band
C_GRID = "#e6e8ec"  # subtle chart gridlines

# Palette for multi-series / multi-curve plots
PALETTE = [C_PRIMARY, C_SECONDARY, C_TERTIARY, "#2a78d6", C_SYNTH, "#8c6d1f", "#4e79a7", "#59a14f"]


@dataclass
class CanonicalSeries:
    key: str
    label: str
    group: str
    values: np.ndarray  # float64
    times_ns: np.ndarray  # int64 nanoseconds
    fs_hz: float
    unit: str
    is_synthetic: bool
    overview_slice: tuple[int, int]  # (start, end) indices for zoomed-out view
    zoom_slice: tuple[int, int]  # (start, end) indices for zoomed-in view
    time_unit: str  # "s", "min", "h" for overview x-axis
    zoom_time_unit: str  # "s", "ms", "min" for zoom x-axis
    note: str = ""


_CACHE: dict[str, list[analyze.Series]] = {}


def _cached_load(group_key: str, loader: Any) -> list[analyze.Series]:
    if group_key not in _CACHE:
        _CACHE[group_key] = loader()
    return _CACHE[group_key]


def _regular_times_ns(n: int, fs_hz: float) -> np.ndarray:
    step_ns = int(round(1e9 / fs_hz))
    return np.arange(n, dtype=np.int64) * step_ns


def _to_ns(times: np.ndarray) -> np.ndarray:
    return times.astype("datetime64[ns]").view(np.int64)


def load_canonical(key: str) -> CanonicalSeries:
    """Load one canonical real-world or diagnostic synthetic series."""
    if key == "ecg":
        ss = _cached_load("mitdb", analyze.load_mitdb)
        s = next(x for x in ss if x.name == "rec100_MLII")
        x = s.values[:60_000]
        return CanonicalSeries(
            key="ecg",
            label="MIT-BIH ECG (360 Hz)",
            group="MIT-BIH ECG",
            values=x,
            times_ns=_regular_times_ns(len(x), 360.0),
            fs_hz=360.0,
            unit="mV",
            is_synthetic=False,
            overview_slice=(0, 3600),  # 10 s
            zoom_slice=(700, 1450),  # ~2.1 s (~3 QRS heartbeats)
            time_unit="s",
            zoom_time_unit="s",
            note="0.005 mV ADC grid; sharp QRS peaks",
        )
    if key == "seismic":
        ss = _cached_load("iris", analyze.load_iris_seismic)
        s = next(x for x in ss if x.name == "ANMO_BHZ_mps")
        # 60,000 samples (25 min) centered on the M7.8 earthquake arrival & peak
        x = np.ascontiguousarray(s.values[160_000:220_000])
        return CanonicalSeries(
            key="seismic",
            label="IRIS Seismic (40 Hz, M7.8)",
            group="IRIS Seismic",
            values=x,
            times_ns=_regular_times_ns(len(x), 40.0),
            fs_hz=40.0,
            unit="m/s",
            is_synthetic=False,
            overview_slice=(15_000, 45_000),  # 12.5 min around main wave
            zoom_slice=(30_500, 32_500),  # 50 s of peak oscillation
            time_unit="min",
            zoom_time_unit="s",
            note="24-bit sigma-delta broadband velocity",
        )
    if key == "cwru":
        ss = _cached_load("cwru", analyze.load_cwru)
        s = next(x for x in ss if x.name == "normal_48k_DE")
        x = s.values[:60_000]
        return CanonicalSeries(
            key="cwru",
            label="CWRU Vibration (48 kHz)",
            group="CWRU Vibration",
            values=x,
            times_ns=_regular_times_ns(len(x), 48_000.0),
            fs_hz=48_000.0,
            unit="g",
            is_synthetic=False,
            overview_slice=(0, 12_000),  # 250 ms
            zoom_slice=(2000, 2600),  # 12.5 ms
            time_unit="ms",
            zoom_time_unit="ms",
            note="Hidden 2.086e-4 ADC calibration step",
        )
    if key == "power":
        ss = _cached_load("uci_power", analyze.load_uci_household_power)
        s = next(x for x in ss if x.name == "Global_active_power")
        x = np.ascontiguousarray(s.values[:60_000])
        t = _to_ns(s.times[:60_000]) if s.times is not None else _regular_times_ns(len(x), 1.0 / 60.0)
        return CanonicalSeries(
            key="power",
            label="UCI Power (1 min)",
            group="UCI Power",
            values=x,
            times_ns=t,
            fs_hz=1.0 / 60.0,
            unit="kW",
            is_synthetic=False,
            overview_slice=(0, 2880),  # 48 h
            zoom_slice=(400, 760),  # 6 h
            time_unit="h",
            zoom_time_unit="h",
            note="Smart-meter steps & appliance spikes w/ NaN gaps",
        )
    if key == "hydraulic":
        ss = _cached_load("uci_hydraulic", analyze.load_uci_hydraulic)
        s = next(x for x in ss if x.name == "PS1_100Hz")
        x = np.ascontiguousarray(s.values[:60_000])  # 10 cycles of 60 s at 100 Hz
        return CanonicalSeries(
            key="hydraulic",
            label="UCI Hydraulic PS1 (100 Hz)",
            group="UCI Hydraulic",
            values=x,
            times_ns=_regular_times_ns(len(x), 100.0),
            fs_hz=100.0,
            unit="bar",
            is_synthetic=False,
            overview_slice=(0, 18_000),  # 3 full 60-s cycles
            zoom_slice=(5500, 7500),  # 20 s across a pressure step & settling
            time_unit="s",
            zoom_time_unit="s",
            note="Industrial PLC hydraulic pressure cycles",
        )
    if key == "skab":
        ss = _cached_load("skab", analyze.load_skab)
        s = next(x for x in ss if x.name == "Pressure")
        x = np.ascontiguousarray(s.values)
        t = _to_ns(s.times) if s.times is not None else _regular_times_ns(len(x), 1.0)
        return CanonicalSeries(
            key="skab",
            label="SKAB Industrial Pressure (1 Hz)",
            group="SKAB Industrial",
            values=x,
            times_ns=t,
            fs_hz=1.0,
            unit="bar",
            is_synthetic=False,
            overview_slice=(0, 3600),  # 1 h
            zoom_slice=(900, 1500),  # 10 min
            time_unit="min",
            zoom_time_unit="min",
            note="1 Hz water-plant PLC w/ real clock drops",
        )
    if key == "imu":
        ss = _cached_load("imu", analyze.load_smartphone_imu)
        s = next(x for x in ss if x.name == "walk_ax")
        x = np.ascontiguousarray(s.values)
        t = _to_ns(s.times) if s.times is not None else _regular_times_ns(len(x), 50.0)
        return CanonicalSeries(
            key="imu",
            label="Smartphone IMU walk_ax (~50 Hz)",
            group="Smartphone IMU",
            values=x,
            times_ns=t,
            fs_hz=50.0,
            unit="m/s²",
            is_synthetic=False,
            overview_slice=(0, len(x)),
            zoom_slice=(200, 420),  # ~4 s of walking strides
            time_unit="s",
            zoom_time_unit="s",
            note="Real jittered millisecond phone clock (dt 16–177 ms)",
        )
    if key == "binance":
        ss = _cached_load("binance", analyze.load_binance_trades)
        s = next(x for x in ss if x.name == "BTCUSDT_price")
        x = np.ascontiguousarray(s.values[:60_000])
        t = _to_ns(s.times[:60_000]) if s.times is not None else _regular_times_ns(len(x), 10.0)
        return CanonicalSeries(
            key="binance",
            label="Binance BTC/USDT (irregular)",
            group="Binance Trades",
            values=x,
            times_ns=t,
            fs_hz=10.0,
            unit="USD",
            is_synthetic=False,
            overview_slice=(0, 15_000),
            zoom_slice=(4000, 5000),
            time_unit="min",
            zoom_time_unit="s",
            note="Irregular ms trade arrivals, $0.01 decimal prices",
        )
    if key == "noisy-sine":
        x = np.ascontiguousarray(synth_minute("noisy-sine", 0))
        return CanonicalSeries(
            key="noisy-sine",
            label="Synthetic: Noisy Sine (1 kHz)",
            group="Synthetic",
            values=x,
            times_ns=_regular_times_ns(len(x), 1000.0),
            fs_hz=1000.0,
            unit="amp",
            is_synthetic=True,
            overview_slice=(0, 2000),  # 2 s
            zoom_slice=(400, 700),  # 300 ms (~3 cycles)
            time_unit="s",
            zoom_time_unit="ms",
            note="9.87 Hz sine + σ=5 white noise (noise-floor test)",
        )
    if key == "impulses":
        x = np.ascontiguousarray(synth_minute("impulses", 0))
        return CanonicalSeries(
            key="impulses",
            label="Synthetic: Impulses (1 kHz)",
            group="Synthetic",
            values=x,
            times_ns=_regular_times_ns(len(x), 1000.0),
            fs_hz=1000.0,
            unit="amp",
            is_synthetic=True,
            overview_slice=(0, 3000),  # 3 s
            zoom_slice=(0, 600),  # 600 ms containing sharp spikes
            time_unit="s",
            zoom_time_unit="ms",
            note="Uniform baseline + sparse +500 single-sample impulses",
        )
    if key == "pyrometer":
        t_all, x_all, centers = prune_pyrometer(0)
        busy_h = int(np.argmax(np.bincount((centers // 3600).astype(int), minlength=24)))
        t, x = prune_blocks("pyrometer", 0, 1)[busy_h]
        return CanonicalSeries(
            key="pyrometer",
            label="Synthetic: Furnace Pyrometer (1 Hz)",
            group="Synthetic",
            values=np.ascontiguousarray(x, dtype=np.float64),
            times_ns=np.ascontiguousarray(t, dtype=np.int64),
            fs_hz=1.0,
            unit="°C",
            is_synthetic=True,
            overview_slice=(0, len(x)),  # 1 h
            zoom_slice=(1200, 2000),  # ~13 min
            time_unit="min",
            zoom_time_unit="min",
            note="Quiet baseline + narrow high-temp furnace spikes",
        )
    raise KeyError(f"Unknown canonical dataset key: {key!r}")


# ---------------------------------------------------------------------------
# Plotting helpers
# ---------------------------------------------------------------------------


def _time_scale(unit: str) -> float:
    return {"ns": 1.0, "us": 1e3, "ms": 1e6, "s": 1e9, "min": 60e9, "h": 3600e9}[unit]


def decimate_envelope(x: np.ndarray, y: np.ndarray, max_pts: int = 2400) -> tuple[np.ndarray, np.ndarray]:
    """Min-max envelope decimation for zoomed-out plots so SVGs stay small without hiding peaks."""
    n = len(x)
    if n <= max_pts:
        return x, y
    bins = max_pts // 2
    edges = np.linspace(0, n, bins + 1, dtype=np.int64)
    out_x: list[float] = []
    out_y: list[float] = []
    for i in range(bins):
        a, b = int(edges[i]), int(edges[i + 1])
        if b <= a:
            continue
        seg = y[a:b]
        finite = np.flatnonzero(np.isfinite(seg))
        if len(finite) == 0:
            out_x.append(float(x[a]))
            out_y.append(np.nan)
            continue
        lo_i = int(finite[int(np.argmin(seg[finite]))])
        hi_i = int(finite[int(np.argmax(seg[finite]))])
        if lo_i <= hi_i:
            out_x.extend([float(x[a + lo_i]), float(x[a + hi_i])])
            out_y.extend([float(seg[lo_i]), float(seg[hi_i])])
        else:
            out_x.extend([float(x[a + hi_i]), float(x[a + lo_i])])
            out_y.extend([float(seg[hi_i]), float(seg[lo_i])])
    return np.asarray(out_x), np.asarray(out_y)


def tidy_ax(ax: plt.Axes) -> None:
    ax.grid(True, color=C_GRID, lw=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def plot_zoom_expo(
    rows: list[dict[str, Any]],
    *,
    figsize_per_row: float = 2.65,
    width: float = 11.4,
    comp_color: str = C_PRIMARY,
    comp_label: str = "compressed",
    show_kept_dots: bool = False,
) -> plt.Figure:
    """Unified Data Expo chart: one row per signal with:
      - Left panel: zoomed-out overview with shaded zoom window
      - Right top: zoomed-in detail (original grey vs compressed colored)
      - Right bottom: synchronized residual strip (compressed - original)

    Each row dict has:
      title: str (right-aligned/left-aligned header including ratio & error)
      t_ov, y_raw_ov, y_comp_ov: overview arrays (optional kept_t_ov, kept_y_ov for prune)
      t_zm, y_raw_zm, y_comp_zm: zoomed-in arrays (optional kept_t_zm, kept_y_zm for prune)
      zoom_span_ov: (t0, t1) in overview x-units to shade
      ov_xlabel, zm_xlabel, ylabel: str
      res_ylim: optional (lo, hi) to lock residual axis across compare tabs!
      y_ylim_zm: optional (lo, hi) to lock zoom y-axis across compare tabs!
      is_synthetic: bool (optional, adds subtle tag)
    """
    nrows = len(rows)
    fig = plt.figure(figsize=(width, figsize_per_row * nrows + 0.45), layout="constrained")
    outer = fig.add_gridspec(nrows, 2, width_ratios=[1.22, 1.38], hspace=0.40, wspace=0.22)

    for i, r in enumerate(rows):
        ax_ov = fig.add_subplot(outer[i, 0])
        right = outer[i, 1].subgridspec(2, 1, height_ratios=[2.3, 1.0], hspace=0.08)
        ax_zm = fig.add_subplot(right[0])
        ax_res = fig.add_subplot(right[1], sharex=ax_zm)

        # Overview (decimated if long)
        tx_raw, y_raw = decimate_envelope(r["t_ov"], r["y_raw_ov"], max_pts=2000)
        ax_ov.plot(tx_raw, y_raw, color=C_RAW, lw=0.85, label="original", zorder=1)
        if "kept_t_ov" in r:
            ax_ov.plot(r["kept_t_ov"], r["kept_y_ov"], color=comp_color, lw=1.05, label=comp_label, zorder=2)
        else:
            tx_c, y_c = decimate_envelope(r["t_ov"], r["y_comp_ov"], max_pts=2000)
            ax_ov.plot(tx_c, y_c, color=comp_color, lw=0.95, alpha=0.9, label=comp_label, zorder=2)

        z0, z1 = r["zoom_span_ov"]
        ax_ov.axvspan(z0, z1, color=C_ZOOM_BG, alpha=0.75, zorder=0)
        ax_ov.axvline(z0, color=C_ZOOM_EDGE, lw=0.7, ls="--", alpha=0.7)
        ax_ov.axvline(z1, color=C_ZOOM_EDGE, lw=0.7, ls="--", alpha=0.7)
        ax_ov.set_xlim(float(r["t_ov"][0]), float(r["t_ov"][-1]))
        ax_ov.set_ylabel(r["ylabel"], fontsize=8.5)
        ax_ov.set_xlabel(r["ov_xlabel"], fontsize=8)
        title_color = C_SYNTH if r.get("is_synthetic") else "#1a1a1a"
        ax_ov.set_title(r["title"], loc="left", fontsize=8.6, fontweight="bold", color=title_color)
        ax_ov.tick_params(labelsize=7.8)
        tidy_ax(ax_ov)

        # Zoomed-in detail
        ax_zm.plot(r["t_zm"], r["y_raw_zm"], color=C_RAW, lw=1.1, label="original", zorder=1)
        if "kept_t_zm" in r:
            ax_zm.plot(r["t_zm"], r["y_comp_zm"], color=comp_color, lw=1.3, label=comp_label, zorder=2)
            if show_kept_dots and len(r["kept_t_zm"]) > 0:
                ax_zm.plot(
                    r["kept_t_zm"],
                    r["kept_y_zm"],
                    "o",
                    color=comp_color,
                    ms=3.4,
                    mec="#fff",
                    mew=0.4,
                    zorder=3,
                    label="kept points",
                )
        else:
            ax_zm.plot(r["t_zm"], r["y_comp_zm"], color=comp_color, lw=1.25, label=comp_label, zorder=2)
        if r.get("y_ylim_zm") is not None:
            ax_zm.set_ylim(*r["y_ylim_zm"])
        ax_zm.set_xlim(float(r["t_zm"][0]), float(r["t_zm"][-1]))
        ax_zm.set_title(r.get("zoom_title", "Zoomed in"), loc="left", fontsize=8.2, color="#444")
        ax_zm.tick_params(labelsize=7.8, labelbottom=False)
        tidy_ax(ax_zm)

        # Residual strip
        res = r["y_comp_zm"] - r["y_raw_zm"]
        f = res[np.isfinite(res)]
        peak = float(np.max(np.abs(f))) if len(f) else 0.0
        ax_res.axhline(0.0, color="#666", lw=0.7, ls=":")
        if peak == 0.0 and r.get("res_ylim") is None:
            ax_res.plot(r["t_zm"], res, color=comp_color, lw=1.0, zorder=2)
            ax_res.set_ylim(-1.0, 1.0)
            ax_res.set_yticks([0.0])
            ax_res.set_yticklabels(["0"])
            ax_res.text(
                0.5,
                0.68,
                "exact (0 error)",
                transform=ax_res.transAxes,
                ha="center",
                va="center",
                fontsize=7.6,
                fontweight="bold",
                color=comp_color,
            )
        else:
            ax_res.fill_between(r["t_zm"], 0.0, res, color=C_ERR_FILL, alpha=0.85, zorder=1)
            ax_res.plot(r["t_zm"], res, color=comp_color, lw=0.85, zorder=2)
            if r.get("res_ylim") is not None:
                ax_res.set_ylim(*r["res_ylim"])
            else:
                pad = max(peak * 1.25, 1e-12)
                ax_res.set_ylim(-pad, pad)
        ax_res.set_ylabel("err", fontsize=7.5, color="#555")
        ax_res.set_xlabel(r["zm_xlabel"], fontsize=8)
        ax_res.tick_params(labelsize=7.5)
        tidy_ax(ax_res)

        if i == 0:
            handles, labels = ax_zm.get_legend_handles_labels()
            fig.legend(handles, labels, loc="outside upper right", ncols=len(handles), frameon=False, fontsize=8.8)

    return fig
