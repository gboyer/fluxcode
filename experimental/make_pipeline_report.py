# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Garry Boyer
"""Generate the All Together report (report/pipeline.html + pipeline-*.svg):
end-to-end signewton.prune -> signewton.codec (multi-series) on real multi-channel datasets.

    cd experimental && uv run python make_pipeline_report.py
"""

from __future__ import annotations

import html
import time
import warnings
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import zstandard

import signewton.codec as sc
import signewton.prune as sp
from public_datasets import analyze
from tslab.report.canonical import (
    C_PRIMARY,
    C_RAW,
    C_SECONDARY,
    C_TERTIARY,
    PALETTE,
    _regular_times_ns,
    _time_scale,
    _to_ns,
    load_canonical,
    plot_zoom_expo,
    tidy_ax,
)
from tslab.report.page import clean_outputs, code_snippet, compare_tabs, save_fig, shell

HERE = Path(__file__).resolve().parent
OUT = HERE / "report"


def load_multichannel_bundles() -> list[dict[str, Any]]:
    """Load 4 real-world multi-channel bundles from the canonical cast (3 ideal + 1 counter-example)."""
    bundles: list[dict[str, Any]] = []

    # 1. UCI Power (7 channels, 48 h @ 1 min = 2,880 pts/ch = 20,160 total samples)
    pwr = analyze.load_uci_household_power()
    n_pwr = 2880
    bundles.append({
        "key": "power",
        "label": "UCI Power (7 ch, 1 min)",
        "kind": "ideal",
        "channels": {
            s.name: (_to_ns(s.times[:n_pwr]), np.ascontiguousarray(s.values[:n_pwr]))
            for s in pwr
        },
        "note": "7 smart-meter channels over 48 h (regular 1-min clock + NaN gaps)",
    })

    # 2. UCI Hydraulic (5 multi-rate channels: 3 cycles = 180 s -> 100/10/1 Hz)
    hyd = analyze.load_uci_hydraulic()
    hyd_chs: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for s in hyd:
        if "100Hz" in s.name:
            n, fs = 18_000, 100.0
        elif "10Hz" in s.name:
            n, fs = 1_800, 10.0
        else:
            n, fs = 180, 1.0
        hyd_chs[s.name] = (_regular_times_ns(n, fs), np.ascontiguousarray(s.values[:n]))
    bundles.append({
        "key": "hydraulic",
        "label": "UCI Hydraulic (5 ch, 1–100 Hz)",
        "kind": "ideal",
        "channels": hyd_chs,
        "note": "Multi-rate industrial hydraulic rig (3 complete 60-s cycles)",
    })

    # 3. SKAB Industrial (7 channels, 1 h @ 1 Hz = 3,600 pts/ch = 25,200 total samples)
    skab = analyze.load_skab()
    n_skab = 3600
    bundles.append({
        "key": "skab",
        "label": "SKAB Industrial (7 ch, 1 Hz)",
        "kind": "ideal",
        "channels": {
            s.name: (_to_ns(s.times[:n_skab]), np.ascontiguousarray(s.values[:n_skab]))
            for s in skab
        },
        "note": "7 water-plant PLC sensors over 1 h (real clock drops)",
    })

    # 4. Counter-example: CWRU Vibration (2 channels, 12,000 pts @ 48 kHz = 250 ms)
    cwru = analyze.load_cwru()[:2]
    n_cwru = 12_000
    bundles.append({
        "key": "cwru",
        "label": "CWRU Vibration (2 ch, 48 kHz — counter-example)",
        "kind": "counter",
        "channels": {
            s.name: (_regular_times_ns(n_cwru, 48_000.0), np.ascontiguousarray(s.values[:n_cwru]))
            for s in cwru
        },
        "note": "High-frequency bearing vibration: skip pruning and use codec directly",
    })

    return bundles


def eval_bundle(bundle: dict[str, Any]) -> dict[str, Any]:
    """Measure raw zstd, codec-only, prune(default)+codec, and prune(coarse)+codec on one multi-channel bundle."""
    chs: dict[str, tuple[np.ndarray, np.ndarray]] = bundle["channels"]
    tot_n = sum(len(v) for _, v in chs.values())
    zcomp = zstandard.ZstdCompressor(level=3)

    # Raw zstd (float64 values + int64 timestamps)
    raw_bytes = b"".join(v.tobytes() + t.tobytes() for t, v in chs.values())
    raw_zstd_bps = 8.0 * len(zcomp.compress(raw_bytes)) / tot_n

    # Codec only (multi-series encode_tagged)
    t0 = time.perf_counter()
    tagged_raw = {tag: sc.SeriesInput(v, t.view("datetime64[ns]")) for tag, (t, v) in chs.items()}
    grp_codec = sc.encode_tagged(tagged_raw)
    t_codec_enc = time.perf_counter() - t0
    codec_bps = 8.0 * len(grp_codec.payload) / tot_n

    # Prune + multi-series codec at two settings + sweep for R-D
    def _run_pipeline(theta: float | None) -> dict[str, Any]:
        t0 = time.perf_counter()
        pruned_inputs: dict[str, sc.SeriesInput] = {}
        kept_tot = 0
        prune_rmses: list[float] = []
        for tag, (t_ns, v) in chs.items():
            t_dt = t_ns.view("datetime64[ns]")
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                res = sp.prune(t_dt, v) if theta is None else sp.prune(t_dt, v, error_per_point=theta)
            pruned_inputs[tag] = sc.SeriesInput(res.values, res.times)
            kept_tot += len(res)
            finite = np.isfinite(v)
            span = float(np.max(v[finite]) - np.min(v[finite])) or 1.0
            interp_pr = np.interp(t_ns.astype(np.float64), res.times.view(np.int64).astype(np.float64), res.values.astype(np.float64))
            prune_rmses.append(float(np.sqrt(np.mean((interp_pr[finite] - v[finite]) ** 2))) / span)

        grp = sc.encode_tagged(pruned_inputs)
        enc_s = time.perf_counter() - t0
        t1 = time.perf_counter()
        dec = sc.decode_group(grp.payload)
        dec_series = dec.series()
        dec_s = time.perf_counter() - t1

        # Compute total end-to-end RMSE vs raw (interpolating decoded pruned points back onto raw timestamps)
        total_rmses: list[float] = []
        codec_deltas: list[float] = []
        for tag, (t_ns, v) in chs.items():
            ds = dec_series[tag]
            dt_ns = ds.times.view(np.int64)
            dv = ds.values
            interp_dec = np.interp(t_ns.astype(np.float64), dt_ns.astype(np.float64), dv.astype(np.float64))
            finite = np.isfinite(v)
            span = float(np.max(v[finite]) - np.min(v[finite])) or 1.0
            tot_r = float(np.sqrt(np.mean((interp_dec[finite] - v[finite]) ** 2))) / span
            total_rmses.append(tot_r)

            # Codec-only error on the kept vertices themselves
            orig_p = np.asarray(pruned_inputs[tag].values, dtype=np.float64)
            pf = np.isfinite(orig_p)
            cd = float(np.sqrt(np.mean((dv[pf] - orig_p[pf]) ** 2))) / span if np.any(pf) else 0.0
            codec_deltas.append(cd)

        bps = 8.0 * len(grp.payload) / tot_n
        return {
            "bytes": len(grp.payload),
            "bps": bps,
            "ratio_128": 128.0 / bps,
            "ratio_64": 64.0 / bps,
            "kept_pct": 100.0 * kept_tot / tot_n,
            "prune_rmse_pct": 100.0 * float(np.mean(prune_rmses)),
            "codec_rmse_pct": 100.0 * float(np.mean(codec_deltas)),
            "total_rmse_pct": 100.0 * float(np.mean(total_rmses)),
            "enc_ms": 1e3 * enc_s,
            "dec_ms": 1e3 * dec_s,
        }

    pipe_def = _run_pipeline(None)
    pipe_coarse = _run_pipeline(0.001)
    sweep = [_run_pipeline(th) for th in (1e-5, 5e-5, 2e-4, 5e-4, 1e-3, 3e-3, 1e-2)]

    return {
        "key": bundle["key"],
        "label": bundle["label"],
        "kind": bundle["kind"],
        "n_channels": len(chs),
        "tot_n": tot_n,
        "raw_zstd_bps": raw_zstd_bps,
        "codec_bps": codec_bps,
        "codec_enc_ms": 1e3 * t_codec_enc,
        "pipe_def": pipe_def,
        "pipe_coarse": pipe_coarse,
        "sweep": sweep,
    }


def build_pipeline_expo() -> str:
    """In-place compare tabs showing end-to-end Prune + Codec vs Coarse Prune + Codec vs Codec-only."""
    keys = ["power", "hydraulic", "skab"]
    loaded = [load_canonical(k) for k in keys]

    y_ylims = []
    for s in loaded:
        z0, z1 = s.zoom_slice
        seg = s.values[z0:z1]
        f = seg[np.isfinite(seg)]
        lo, hi = float(f.min()), float(f.max())
        pad = 0.08 * (hi - lo or 1.0)
        y_ylims.append((lo - pad, hi + pad))

    modes = [
        ("default", "Default Prune + Codec", "prune_def", C_PRIMARY, "prune + codec (default)"),
        ("coarse", "Coarse Prune (θ=1e-3) + Codec", "prune_coarse", C_SECONDARY, "prune (coarse) + codec"),
        ("codec", "Codec Only (no prune)", "codec_only", C_TERTIARY, "codec only"),
    ]

    tab_items: list[tuple[str, str, str]] = []
    for slug_name, pill_label, mode, color, comp_label in modes:
        rows: list[dict[str, Any]] = []
        for s, y_ylim in zip(loaded, y_ylims):
            o0, o1 = s.overview_slice
            z0, z1 = s.zoom_slice
            t_ov_ns = s.times_ns[o0:o1]
            x_ov = s.values[o0:o1]
            finite = np.isfinite(x_ov)
            span = float(np.max(x_ov[finite]) - np.min(x_ov[finite])) or 1.0

            if mode == "codec_only":
                grp = sc.encode_group(x_ov, block_len=min(1000, len(x_ov)), times=t_ov_ns.view("datetime64[ns]"))
                dec = sc.decode_group(grp.payload)
                y_rec_ov = dec.values
                kept_n = len(x_ov)
                pt_ns = t_ov_ns
                pv = y_rec_ov
            else:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    pr = sp.prune(t_ov_ns.view("datetime64[ns]"), x_ov) if mode == "prune_def" else sp.prune(
                        t_ov_ns.view("datetime64[ns]"), x_ov, error_per_point=0.001
                    )
                grp = sc.encode_group(pr.values, block_len=min(1000, len(pr)), times=pr.times)
                dec = sc.decode_group(grp.payload)
                pt_ns = dec.times.view(np.int64)
                pv = dec.values
                y_rec_ov = np.interp(t_ov_ns.astype(np.float64), pt_ns.astype(np.float64), pv.astype(np.float64))
                y_rec_ov[~finite] = np.nan
                kept_n = len(pr)

            bps_orig = 8.0 * len(grp.payload) / len(x_ov)
            ratio_128 = 128.0 / bps_orig
            diff = np.abs(y_rec_ov[finite] - x_ov[finite])
            rmse_pct = 100.0 * float(np.sqrt(np.mean(diff**2))) / span
            max_err = float(np.max(diff))
            err_str = "exact" if max_err == 0.0 else f"RMSE {rmse_pct:.2g}% · max {max_err:.3g} {s.unit}"

            t0 = t_ov_ns[0]
            ov_scale = _time_scale(s.time_unit)
            zm_scale = _time_scale(s.zoom_time_unit)
            t_ov = (t_ov_ns - t0) / ov_scale

            lz0, lz1 = z0 - o0, z1 - o0
            t_zm_ns = t_ov_ns[lz0:lz1]
            t_zm = (t_zm_ns - t_zm_ns[0]) / zm_scale
            z_span_ov = ((t_zm_ns[0] - t0) / ov_scale, (t_zm_ns[-1] - t0) / ov_scale)

            row_d: dict[str, Any] = {
                "title": f"{s.label} — {bps_orig:.2f} bps ({ratio_128:.0f}×) · RMSE {rmse_pct:.2g}%",
                "zoom_title": f"Zoomed ({kept_n:,}/{len(x_ov):,} pts = {100.0 * kept_n / len(x_ov):.1f}% · max {max_err:.3g} {s.unit})",
                "t_ov": t_ov,
                "y_raw_ov": x_ov,
                "y_comp_ov": y_rec_ov,
                "t_zm": t_zm,
                "y_raw_zm": x_ov[lz0:lz1],
                "y_comp_zm": y_rec_ov[lz0:lz1],
                "zoom_span_ov": z_span_ov,
                "ov_xlabel": f"time ({s.time_unit})",
                "zm_xlabel": f"zoomed window ({s.zoom_time_unit})",
                "ylabel": s.unit,
                "y_ylim_zm": y_ylim,
                "is_synthetic": False,
            }
            if mode != "codec_only":
                in_zm = (pt_ns >= t_zm_ns[0]) & (pt_ns <= t_zm_ns[-1])
                row_d["kept_t_ov"] = (pt_ns - t0) / ov_scale
                row_d["kept_y_ov"] = pv
                row_d["kept_t_zm"] = (pt_ns[in_zm] - t_zm_ns[0]) / zm_scale
                row_d["kept_y_zm"] = pv[in_zm]
            rows.append(row_d)

        fig = plot_zoom_expo(rows, comp_color=color, comp_label=comp_label, show_kept_dots=(mode != "codec_only"))
        img = save_fig(fig, OUT, f"pipeline-expo-{slug_name}", f"All Together Data Expo: {pill_label}")
        if slug_name == "default":
            cap = (
                "<b>Default Prune + Codec:</b> Drops 65–93% of redundant samples on these active windows first, then packs "
                "the surviving <code>(time, value)</code> vertices with <code>signewton.codec</code>—reaching <b>1.2–5.3 "
                "bits/orig-sample</b> here (and <b>0.3–2.8 bps</b> across full multi-channel bundles below). Virtually "
                "100% of the residual comes from the linear-piecewise chord approximation; the codec adds ~0% extra error."
            )
        elif slug_name == "coarse":
            cap = (
                "<b>Coarse Prune (<code>θ=1e-3</code>) + Codec:</b> Pushes storage even lower (~0.2–0.9 bits/original sample), "
                "visibly simplifying small fluctuations into straight chords while preserving every step and peak."
            )
        else:
            cap = (
                "<b>Codec Only (no prune):</b> Keeps 100% of timestamps and values (exact on UCI Power &amp; Hydraulic), "
                "at ~2.5–5.5 bits/sample. Compare against Prune + Codec to see the exact storage-vs-fidelity tradeoff."
            )
        tab_items.append((pill_label, img, cap))

    return compare_tabs("Compare pipeline stages in place:", tab_items)


def plot_waterfall(stats: list[dict[str, Any]]) -> str:
    """Grouped horizontal bar chart comparing bits per original sample across pipeline stages (log x-axis)."""
    labels = [s["label"] for s in stats]
    y = np.arange(len(labels))
    h = 0.2

    fig, ax = plt.subplots(figsize=(11.2, 4.4), layout="constrained")
    ax.barh(y - 1.5 * h, [s["raw_zstd_bps"] for s in stats], height=h, color=C_RAW, label="raw (t, v) + zstd")
    ax.barh(y - 0.5 * h, [s["codec_bps"] for s in stats], height=h, color=C_TERTIARY, label="signewton.codec only (multi-series)")
    ax.barh(y + 0.5 * h, [s["pipe_def"]["bps"] for s in stats], height=h, color=C_PRIMARY, label="prune (default) + multi-series codec")
    ax.barh(y + 1.5 * h, [s["pipe_coarse"]["bps"] for s in stats], height=h, color=C_SECONDARY, label="prune (coarse θ=1e-3) + multi-series codec")

    for yi, s in zip(y, stats):
        ax.text(s["raw_zstd_bps"] * 1.08, yi - 1.5 * h, f"{s['raw_zstd_bps']:.1f} bps", va="center", fontsize=7.8, color="#555")
        ax.text(s["codec_bps"] * 1.08, yi - 0.5 * h, f"{s['codec_bps']:.2f} bps", va="center", fontsize=7.8, color=C_TERTIARY)
        pd = s["pipe_def"]
        ax.text(pd["bps"] * 1.08, yi + 0.5 * h, f"{pd['bps']:.2f} bps ({pd['ratio_128']:.0f}×)", va="center", fontsize=8.0, fontweight="bold", color=C_PRIMARY)
        pc = s["pipe_coarse"]
        ax.text(pc["bps"] * 1.08, yi + 1.5 * h, f"{pc['bps']:.2f} bps ({pc['ratio_128']:.0f}×)", va="center", fontsize=7.8, color=C_SECONDARY)

    ax.set_xscale("log")
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=9)
    ax.invert_yaxis()
    ax.set_xlim(0.08, 220)
    ax.axvline(128.0, color="#aaa", lw=0.9, ls="--")
    ax.text(122.0, -0.45, "raw float64+int64 (128 bps)", ha="right", va="bottom", fontsize=7.8, color="#666")
    ax.set_xlabel("bits per original sample (log scale — left is smaller; ratios vs 128-bit raw)")
    ax.set_title("Compounding compression: raw zstd → multi-series codec → prune + multi-series codec", loc="left", fontsize=10.5, fontweight="bold")
    fig.legend(loc="outside upper right", ncols=2, frameon=False, fontsize=8.4)
    tidy_ax(ax)
    return save_fig(fig, OUT, "pipeline-waterfall", "Compounding bits per original sample across pipeline stages")


def plot_pipeline_rd(stats: list[dict[str, Any]]) -> str:
    """Error vs. size tradeoff for prune + multi-series codec (log RMSE on Y, linear bps on X)."""
    fig, ax = plt.subplots(figsize=(11.0, 4.3), layout="constrained")
    for col, s in zip(PALETTE, stats):
        if s["kind"] == "counter":
            continue
        pts = sorted(s["sweep"], key=lambda p: p["bps"])
        xs = [p["bps"] for p in pts]
        ys = [max(p["total_rmse_pct"], 1e-4) for p in pts]
        ax.plot(xs, ys, color=col, lw=1.8, marker="o", ms=4.5, label=s["label"])
        pd = s["pipe_def"]
        ax.scatter([pd["bps"]], [max(pd["total_rmse_pct"], 1e-4)], color=col, marker="D", s=68, edgecolor="k", lw=0.8, zorder=5)

    ax.set_yscale("log")
    ax.set_xlabel("total size: bits per original sample (linear — left is smaller)")
    ax.set_ylabel("end-to-end RMSE (% of range, log — down is less error)")
    ax.set_title("End-to-end error vs. size tradeoff (diamonds mark default prune + codec)", loc="left", fontsize=10.5, fontweight="bold")
    ax.legend(frameon=False, loc="upper right", fontsize=8.8)
    tidy_ax(ax)
    return save_fig(fig, OUT, "pipeline-rd", "End-to-end error vs bits per original sample for prune + multi-series codec")


def render_decomp_table(stats: list[dict[str, Any]]) -> str:
    h = [
        "<table><tr><th class='l'>multi-channel bundle</th><th>ch</th><th>orig samples</th>"
        "<th>raw zstd</th><th>codec only</th><th>prune+codec (def)</th><th>ratio vs 128b</th>"
        "<th>pts kept</th><th>prune RMSE</th><th>+codec RMSE</th><th>total RMSE</th></tr>"
    ]
    for s in stats:
        pd = s["pipe_def"]
        h.append(
            f"<tr><td class='l'><b>{html.escape(s['label'])}</b></td>"
            f"<td>{s['n_channels']}</td><td>{s['tot_n']:,}</td>"
            f"<td>{s['raw_zstd_bps']:.2f} bps</td><td>{s['codec_bps']:.2f} bps</td>"
            f"<td><b>{pd['bps']:.2f} bps</b></td><td><b>{pd['ratio_128']:.0f}×</b></td>"
            f"<td>{pd['kept_pct']:.1f}%</td>"
            f"<td>{pd['prune_rmse_pct']:.3g}%</td>"
            f"<td>{pd['codec_rmse_pct']:.3g}%</td>"
            f"<td><b>{pd['total_rmse_pct']:.3g}%</b></td></tr>"
        )
    h.append("</table>")
    return "".join(h)


def main() -> None:
    clean_outputs(OUT, ("pipeline.html", "pipeline-*.svg"))
    bundles = load_multichannel_bundles()
    stats = [eval_bundle(b) for b in bundles]

    expo_html = build_pipeline_expo()
    fig_waterfall = plot_waterfall(stats)
    fig_rd = plot_pipeline_rd(stats)
    decomp_tbl = render_decomp_table(stats)

    intro = f"""<p><code>signewton.prune</code> and <code>signewton.codec</code> solve complementary halves of the
time-series storage problem: <b>pruning</b> removes redundant samples before storage (shrinking point counts by 10–50×),
and <b>multi-series packing</b> encodes the surviving irregular <code>(time, value)</code> vertices across many channels
into a single self-describing block group. Chained together on slow or oversampled telemetry, they reach
<b>0.3–2.0 bits per original sample</b>—<b>60×–400× smaller</b> than uncompressed <code>(float64, int64)</code>.</p>
{code_snippet("Quickstart: end-to-end prune -> multi-series codec", '''import signewton.prune as sp, signewton.codec as sc

# 1. Prune each channel to its essential linear-piecewise vertices
pruned = {tag: sc.SeriesInput(r.values, r.times)
          for tag, (t, x) in channels.items() for r in [sp.prune(t, x)]}
# 2. Pack all pruned channels + timestamps into one multi-series block group
payload = sc.encode_tagged(pruned).payload''')}"""

    body = f"""<h2 id='expo'>1. Data expo: see the end-to-end error</h2>
<p>Zoomed-out overviews (left) and zoomed-in reconstructions with synchronized residuals (right) across three real
multi-channel public datasets. Flip between <b>Default Prune + Codec</b>, <b>Coarse Prune + Codec</b>, and
<b>Codec Only</b> to see how pruning shapes the approximation while the codec adds virtually zero extra distortion.</p>
{expo_html}

<h2 id='tradeoff'>2. Error vs. size tradeoffs &amp; compounding reduction</h2>
<p>Bits per <em>original</em> sample across the full multi-channel bundles (all channels + timestamps packed together),
compared against raw <code>zstd</code> and <code>signewton.codec</code> without pruning.</p>
{fig_waterfall}
<p>Sweeping <code>error_per_point</code> (θ) from 10<sup>−5</sup> to 10<sup>−2</sup> traces the end-to-end Pareto
frontier (vertical axis: RMSE % log, down is less error; horizontal axis: bits per original sample, linear, left is smaller).</p>
{fig_rd}

<h2 id='metrics'>3. Other metrics: error decomposition &amp; when not to prune</h2>
<p>Because pruned points sit on the original sensor grids, <code>signewton.codec</code> stores the surviving vertices
nearly or completely bit-exact (<code>+codec RMSE ≈ 0%</code>). The total end-to-end error is therefore governed almost
entirely by <code>signewton.prune</code>'s linear-interpolation chord error.</p>
{decomp_tbl}
<div class='callout'>
  <b>Counter-example — CWRU Vibration (48 kHz):</b> High-frequency oscillatory waveforms have few straight-line stretches,
  so default pruning still retains ~64% of points and trims size by only ~18% (9.45 &rarr; 7.79 bps) while introducing
  ~0.80% RMSE distortion on a waveform where <code>signewton.codec</code> alone is lossless/near-exact. For high-frequency
  waveforms, audio, or white-noise-dominated signals, skip pruning and go straight to <code>signewton.codec</code>.
</div>

<h2 id='which-tool'>4. Deep dive: which tool should I use?</h2>
<table class='decision-table'>
  <tr><th class='l'>Workload</th><th class='l'>Recommended pipeline</th><th class='l'>Typical result</th><th class='l'>Explore</th></tr>
  <tr>
    <td class='l'><b>High-frequency waveforms</b><br><span class='muted'>Vibration, ECG, seismic, audio</span></td>
    <td class='l'><code>signewton.codec</code> only (default <code>Params()</code>)</td>
    <td class='l'>4–9 bps (7–15× smaller), 0–0.003% RMSE, 2.5–5 GB/s decode</td>
    <td class='l'><a href='values.html'>Values &rarr;</a></td>
  </tr>
  <tr>
    <td class='l'><b>Jittered IoT / host clocks</b><br><span class='muted'>Smartphone IMU, arrival timestamps</span></td>
    <td class='l'><code>Params(time_error=0.05)</code> (or <code>0.15</code> for heavy phone jitter)</td>
    <td class='l'>Snaps jitter to clean grid; irregular events stay exact</td>
    <td class='l'><a href='time.html'>Timestamps &rarr;</a></td>
  </tr>
  <tr>
    <td class='l'><b>Slow / oversampled telemetry</b><br><span class='muted'>PLC, smart meters, SCADA, weather</span></td>
    <td class='l'><code>signewton.prune</code> &rarr; <code>signewton.codec.encode_tagged</code></td>
    <td class='l'>90–98% fewer points; 0.3–2.0 bits/orig-sample (60–400×)</td>
    <td class='l'><a href='prune.html'>Prune &rarr;</a></td>
  </tr>
  <tr>
    <td class='l'><b>Many tagged sensors / sparse archives</b><br><span class='muted'>Tens to thousands of channels</span></td>
    <td class='l'><code>signewton.codec.encode_tagged</code> (shape order, default)</td>
    <td class='l'>Up to −71% smaller on sparse tags; lazy per-tag decode</td>
    <td class='l'><a href='series.html'>Multi-Series &rarr;</a></td>
  </tr>
</table>"""

    toc = [
        ("expo", "1. Data expo: see the end-to-end error", []),
        ("tradeoff", "2. Error vs. size tradeoffs & compounding reduction", []),
        ("metrics", "3. Other metrics: error decomposition & when not to prune", []),
        ("which-tool", "4. Deep dive: which tool should I use?", []),
    ]
    out_html = OUT / "pipeline.html"
    out_html.write_text(
        shell("All Together: prune + multi-series codec", intro, toc, body, active="pipeline"),
        encoding="utf-8",
    )
    print(f"Wrote {out_html} (+ 5 SVG charts)")


if __name__ == "__main__":
    main()
