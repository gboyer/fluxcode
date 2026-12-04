# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Garry Boyer
"""Generate the Multi-Series report (report/series.html + series-*.svg) from bench/MULTISERIES_results.json.

    cd experimental && uv run python make_series_report.py
"""

from __future__ import annotations

import html
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from tslab.report.page import clean_outputs, code_snippet, collapsible_table, save_fig, shell

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
OUT = HERE / "report"
RESULTS_JSON = REPO / "bench" / "MULTISERIES_results.json"

SCENARIO_LABELS = {
    "sparse-1d": "1,000 sparse tags\n(1–12 pts/day)",
    "plant-mix-1h-10m": "300 plant tags\n(1 h, 10-min blks)",
    "plant-mix-1h": "300 plant tags\n(1 h, 1 blk/tag)",
    "plant-mix-exc-1d": "244 deadband tags\n(1 day, 3.4M pts)",
    "appliances-8": "UCI Appliances\n(7 smooth + noise)",
    "plant+waveforms": "Plant + 7 CWRU\nvibration waveforms",
    "real-mixed": "Real mixed\n(39 sensors, 2.9M)",
    "hydraulic-10cyc": "UCI Hydraulic rig\n(17 ch, 1–100 Hz)",
}


def pct_delta(val: float, ref: float) -> float:
    return (val - ref) / ref * 100.0


def fmt_pct(p: float) -> str:
    sign = "+" if p > 0.05 else ("−" if p < -0.05 else "")
    return f"{sign}{abs(p):.1f}%"


def plot_size_comparison(rows: list[dict]) -> str:
    """Horizontal bar chart: tagged multi-series size delta vs compressing separately + raw tags (default settings)."""
    # Show dense/mixed scenarios on the left panel, and 1,000 sparse tags (-71%) as a dedicated
    # callout panel so the x-axis isn't squashed by -71%.
    sparse = [r for r in rows if r["scenario"] == "sparse-1d"]
    others = [r for r in rows if r["scenario"] != "sparse-1d"]
    # Sort others from biggest saving to largest overhead under default settings (shape order, effort 4)
    others.sort(key=lambda r: pct_delta(r["tagged_shape"], r["separate"]))

    fig, (ax_main, ax_sp) = plt.subplots(
        1, 2, figsize=(10.5, 4.2), gridspec_kw={"width_ratios": [3.4, 1.05]}, constrained_layout=True
    )

    y = np.arange(len(others))
    shp = [pct_delta(r["tagged_shape"], r["separate"]) for r in others]
    bar_colors = ["#3f007d" if v <= 0 else "#8e99a4" for v in shp]

    ax_main.axvline(0.0, color="#555", lw=1.0, zorder=1)
    ax_main.barh(y, shp, height=0.56, color=bar_colors, zorder=2)

    for yi, val in zip(y, shp):
        off = -0.25 if val < 0 else 0.25
        ha = "right" if val < 0 else "left"
        col = "#3f007d" if val <= 0 else "#555"
        ax_main.text(
            val + off,
            yi,
            fmt_pct(val),
            va="center",
            ha=ha,
            fontsize=8.8,
            fontweight="bold",
            color=col,
        )

    ax_main.set_yticks(y)
    ax_main.set_yticklabels([SCENARIO_LABELS.get(r["scenario"], r["scenario"]) for r in others], fontsize=8.8)
    ax_main.invert_yaxis()
    ax_main.set_xlabel("Size vs. compressing separately + raw tags (%) — lower is smaller", fontsize=9)
    ax_main.set_title("Packing series together vs. separately (default settings)", fontsize=10.5, fontweight="bold")
    ax_main.set_xlim(-8.5, 6.2)
    ax_main.grid(axis="x", linestyle=":", alpha=0.5)
    for side in ("top", "right"):
        ax_main.spines[side].set_visible(False)

    if sparse:
        r = sparse[0]
        val = pct_delta(r["tagged_shape"], r["separate"])
        ax_sp.axhline(0.0, color="#555", lw=1.0)
        ax_sp.bar([0], [val], width=0.5, color="#3f007d", zorder=2)
        ax_sp.text(
            0,
            val - 2.5,
            fmt_pct(val),
            ha="center",
            va="top",
            fontsize=9.5,
            fontweight="bold",
            color="#3f007d",
        )
        ax_sp.set_xticks([0])
        ax_sp.set_xticklabels(["together\n(default)"], fontsize=8.8)
        ax_sp.set_xlim(-0.7, 0.7)
        ax_sp.set_ylim(-84, 5)
        ax_sp.set_ylabel("Size vs. separate (%)", fontsize=9)
        ax_sp.set_title("1,000 sparse tags\n(1–12 pts/day)", fontsize=10, fontweight="bold")
        ax_sp.grid(axis="y", linestyle=":", alpha=0.5)
        for side in ("top", "right"):
            ax_sp.spines[side].set_visible(False)

    return save_fig(
        fig,
        OUT,
        "series-size",
        "Tagged multi-series block group size vs compressing separately + raw tags across 8 workloads",
    )


def plot_decode_speed(rows: list[dict]) -> str:
    """Decode & encode speedup chart comparing separate groups vs tagged group + lazy .series()."""
    dense_order = [
        "plant-mix-1h",
        "plant-mix-1h-10m",
        "hydraulic-10cyc",
        "appliances-8",
        "plant-mix-exc-1d",
        "plant+waveforms",
        "real-mixed",
    ]
    by_name = {r["scenario"]: r for r in rows}
    dense = [by_name[k] for k in dense_order if k in by_name]
    sparse = by_name.get("sparse-1d")

    fig, (ax_l, ax_sp, ax_r) = plt.subplots(
        1,
        3,
        figsize=(11.2, 4.4),
        gridspec_kw={"width_ratios": [2.5, 1.0, 2.2]},
        constrained_layout=True,
    )

    # Left: Dense/mixed decode speedup (separate_s / tagged_s)
    y = np.arange(len(dense))
    h = 0.26
    sp_view = [r["decode_separate_s"] / r["decode_tagged_view_s"] for r in dense]
    sp_one = [r["decode_separate_s"] / r["decode_tagged_one_s"] for r in dense]
    sp_all = [r["decode_separate_s"] / r["decode_tagged_all_s"] for r in dense]

    ax_l.axvline(1.0, color="#555", lw=1.0, linestyle="--")
    ax_l.barh(y - h, sp_view, height=h, color="#2a78d6", label="decode_group + lazy .series()")
    ax_l.barh(y, sp_one, height=h, color="#1a9e77", label="+ 1 tag lookup")
    ax_l.barh(y + h, sp_all, height=h, color="#8e99a4", label="+ eager dict(series())")
    for yi, v in zip(y, sp_view):
        ax_l.text(
            v + 0.04,
            yi - h,
            f"{v:.2f}×",
            va="center",
            ha="left",
            fontsize=8.5,
            fontweight="bold",
            color="#2a78d6",
        )

    ax_l.set_yticks(y)
    ax_l.set_yticklabels([SCENARIO_LABELS.get(r["scenario"], r["scenario"]) for r in dense], fontsize=8.5)
    ax_l.invert_yaxis()
    ax_l.set_xlabel("Decode speedup vs. separate (>1× faster)", fontsize=9)
    ax_l.set_title("Decode speedup: dense & mixed (e4)", fontsize=10, fontweight="bold")
    ax_l.set_xlim(0, max(max(sp_view), max(sp_one), 1.2) * 1.24)
    ax_l.grid(axis="x", linestyle=":", alpha=0.5)
    ax_l.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.18),
        ncol=2,
        fontsize=7.8,
        framealpha=0.9,
    )

    # Middle: 1,000 sparse tags decode speedup callout (kept separate so 6× doesn't squash dense bars)
    if sparse is not None:
        sp_vals = [
            sparse["decode_separate_s"] / sparse["decode_tagged_view_s"],
            sparse["decode_separate_s"] / sparse["decode_tagged_one_s"],
            sparse["decode_separate_s"] / sparse["decode_tagged_all_s"],
        ]
        xs = np.arange(3)
        ax_sp.axhline(1.0, color="#555", lw=1.0, linestyle="--")
        bars = ax_sp.bar(xs, sp_vals, width=0.58, color=["#2a78d6", "#1a9e77", "#8e99a4"], zorder=2)
        for b, v in zip(bars, sp_vals):
            ax_sp.text(
                b.get_x() + b.get_width() / 2,
                v + 0.15,
                f"{v:.2f}×",
                ha="center",
                va="bottom",
                fontsize=8.3,
                fontweight="bold",
                color="#3f007d",
            )
        ax_sp.set_xticks(xs)
        ax_sp.set_xticklabels(["lazy\n.series()", "+ 1 tag", "+ eager\ndict()"], fontsize=8)
        ax_sp.set_ylim(0, max(sp_vals) * 1.18)
        ax_sp.set_ylabel("Decode speedup (×)", fontsize=9)
        ax_sp.set_title("1,000 sparse tags\ndecode speedup", fontsize=10, fontweight="bold")
        ax_sp.grid(axis="y", linestyle=":", alpha=0.5)

    # Right: Encode speedup (separate_s / tagged_s) at effort 1 and effort 4 (all 8 scenarios)
    enc_order = (["sparse-1d"] if sparse is not None else []) + dense_order
    enc_rows = [by_name[k] for k in enc_order if k in by_name]
    y_e = np.arange(len(enc_rows))
    enc_e1 = [r["e1_separate_enc_s"] / r["e1_tagged_enc_s"] for r in enc_rows]
    enc_e4 = [r["e4_separate_enc_s"] / r["e4_tagged_enc_s"] for r in enc_rows]

    ax_r.axvline(1.0, color="#555", lw=1.0, linestyle="--")
    ax_r.barh(y_e - 0.17, enc_e4, height=0.32, color="#3f007d", label="effort 4 (default)")
    ax_r.barh(y_e + 0.17, enc_e1, height=0.32, color="#6a51a3", label="effort 1")
    for yi, v in zip(y_e, enc_e4):
        ax_r.text(v + 0.04, yi - 0.17, f"{v:.2f}×", va="center", ha="left", fontsize=8.3, color="#3f007d")

    ax_r.set_yticks(y_e)
    ax_r.set_yticklabels([r["scenario"] for r in enc_rows], fontsize=8)
    ax_r.invert_yaxis()
    ax_r.set_xlabel("Encode speedup vs. separate (>1× faster)", fontsize=9)
    ax_r.set_title("Encode speedup (all 8 scenarios)", fontsize=10, fontweight="bold")
    ax_r.set_xlim(0, max(max(enc_e4), max(enc_e1)) * 1.24)
    ax_r.grid(axis="x", linestyle=":", alpha=0.5)
    ax_r.legend(loc="lower right", fontsize=8, framealpha=0.9)

    return save_fig(
        fig,
        OUT,
        "series-speed",
        "Rust encode and decode speedup of tagged multi-series groups vs separate groups",
    )


def build_size_table(rows: list[dict]) -> str:
    trs = []
    for r in rows:
        sep = r["separate"]
        inp_p = pct_delta(r["tagged_input"], sep)
        tag_p = pct_delta(r["tagged_tag"], sep)
        shp_p = pct_delta(r["tagged_shape"], sep)
        cls = " class='best'" if shp_p <= 0 else ""
        trs.append(
            "<tr>"
            f"<td><code>{html.escape(r['scenario'])}</code></td>"
            f"<td>{r['series']:,}</td>"
            f"<td>{r['samples']:,}</td>"
            f"<td>{sep:,}</td>"
            f"<td>{fmt_pct(inp_p)}</td>"
            f"<td>{fmt_pct(tag_p)}</td>"
            f"<td{cls}>{fmt_pct(shp_p)}</td>"
            "</tr>"
        )
    return (
        "<table><tr>"
        "<th>Scenario</th><th>Series</th><th>Samples</th><th>Separate (B)</th>"
        "<th>Input order</th><th>Tag order</th><th>Shape order (default)</th>"
        "</tr>"
        + "".join(trs)
        + "</table>"
    )


def build_effort_table(rows: list[dict]) -> str:
    trs = []
    for r in rows:
        e1_p = pct_delta(r["e1_tagged"], r["e1_separate"])
        e2_p = pct_delta(r["e2_tagged"], r["e2_separate"])
        e4_p = pct_delta(r["e4_tagged"], r["e4_separate"])
        trs.append(
            "<tr>"
            f"<td><code>{html.escape(r['scenario'])}</code></td>"
            f"<td>{fmt_pct(e1_p)}</td>"
            f"<td>{fmt_pct(e2_p)}</td>"
            f"<td>{fmt_pct(e4_p)}</td>"
            f"<td>{r['e1_separate_enc_s']*1e3:.2f} / {r['e1_tagged_enc_s']*1e3:.2f} ms</td>"
            f"<td>{r['e4_separate_enc_s']*1e3:.2f} / {r['e4_tagged_enc_s']*1e3:.2f} ms</td>"
            "</tr>"
        )
    return (
        "<table><tr>"
        "<th>Scenario</th><th>e1 size</th><th>e2 size</th><th>e4 size</th>"
        "<th>e1 encode (sep / tag)</th><th>e4 encode (sep / tag)</th>"
        "</tr>"
        + "".join(trs)
        + "</table>"
    )


def build_decode_table(rows: list[dict]) -> str:
    trs = []
    for r in rows:
        trs.append(
            "<tr>"
            f"<td><code>{html.escape(r['scenario'])}</code></td>"
            f"<td>{r['decode_separate_s']*1e3:.2f} ms</td>"
            f"<td>{r['decode_tagged_s']*1e3:.2f} ms</td>"
            f"<td>{r['decode_tagged_view_s']*1e3:.2f} ms</td>"
            f"<td>{r['decode_tagged_one_s']*1e3:.2f} ms</td>"
            f"<td>{r['decode_tagged_all_s']*1e3:.2f} ms</td>"
            "</tr>"
        )
    return (
        "<table><tr>"
        "<th>Scenario</th><th>Separate</th><th>Tagged</th>"
        "<th>+ lazy <code>.series()</code></th><th>+ 1 tag lookup</th><th>+ eager <code>dict()</code></th>"
        "</tr>"
        + "".join(trs)
        + "</table>"
    )


def main() -> None:
    clean_outputs(OUT, ["series*.svg", "series.html"])
    rows = json.loads(RESULTS_JSON.read_text(encoding="utf-8"))
    by_name = {r["scenario"]: r for r in rows}

    size_img = plot_size_comparison(rows)
    speed_img = plot_decode_speed(rows)

    p1h = by_name["plant-mix-1h"]
    sp1d = by_name["sparse-1d"]
    p1h_speed = p1h["decode_separate_s"] / p1h["decode_tagged_view_s"]
    sp_speed = sp1d["decode_separate_s"] / sp1d["decode_tagged_view_s"]
    sp_one_ms = sp1d["decode_tagged_one_s"] * 1e3
    sp_all_ms = sp1d["decode_tagged_all_s"] * 1e3
    sp_sep_ms = sp1d["decode_separate_s"] * 1e3

    intro = f"""<p>Storing hundreds or thousands of sensors as separate compressed blobs adds per-series headers,
zstd frame overhead, and decode setup cost—especially for sparse status, alarm, and setpoint tags.
<code>signewton.codec.encode_tagged(...)</code> packs tens to thousands of tagged series into a single self-describing block
group, cutting storage by <b>5–6%</b> on 300 dense plant tags and <b>71%</b> on 1,000 sparse tags while decoding
<b>{p1h_speed:.2f}–{sp_speed:.2f}× faster</b> with lazy per-tag lookup via <code>.series()</code>.</p>
{code_snippet("Quickstart: multi-series tagged block group", '''import signewton.codec as sc

enc = sc.encode_tagged({
    "PLANT1.U3.TI-101A.PV": sc.SeriesInput(temp, times=t_temp),
    "PLANT1.U3.PIC-204B.SP": sc.SeriesInput(press, times=t_press),
})
temp_view = sc.decode_group(enc.payload).series()["PLANT1.U3.TI-101A.PV"]''')}
<p class='muted'>For chaining <code>signewton.prune</code> into <code>encode_tagged</code> on slow telemetry, see
<a href='pipeline.html'>All Together</a>. You can also tag a single series with <code>tag=...</code> on
<code>encode_group</code>, <code>encode_blocks</code>, and <code>encode_time_blocks</code>. Measured with the Rust codec
(<code>signewton-rs</code> release build) on Apple M3 (AC power) from
<a href='https://github.com/gboyer/signewton/blob/main/bench/MULTISERIES_RESULTS.md'><code>bench/MULTISERIES_RESULTS.md</code></a>.
Design rationale in <a href='https://github.com/gboyer/signewton/blob/main/docs/design/multi-series.md'><code>docs/design/multi-series.md</code></a>.</p>"""

    toc = [
        ("compression", "Compressing together vs. separately", []),
        ("speed", "Encode & decode speed", []),
        ("design", "How multi-series groups work", []),
        ("efforts", "Ordering, effort levels & open issues", []),
    ]

    exc_row = next(r for r in rows if r["scenario"] == "plant-mix-exc-1d")
    exc_slow_pct = round((exc_row["e4_tagged_enc_s"] / exc_row["e4_separate_enc_s"] - 1.0) * 100)

    body = f"""
<h2 id='compression'>Compressing together vs. separately</h2>
<p>Compared against compressing each series separately (plus raw tag bytes), packing mixed plant sensors into one
tagged group with default settings saves <b>5–6%</b> on 300 dense 1&nbsp;s tags, <b>1.2%</b> on a full day of 244
deadband-archived tags (3.4M samples), and <b>71%</b> on 1,000 sparse status/alarm/setpoint tags (where per-group
headers and zstd frames dominate). On small sets of large, strongly bimodal channels (such as the 17-channel
1–100&nbsp;Hz UCI Hydraulic rig), sharing one group-wide byte/bit-plane flag costs up to <b>+4.1%</b>.</p>
<figure class='figure-card'>
  {size_img}
  <figcaption><b>Size vs. compressing separately + raw tags (default settings, effort 4):</b> packing series together
  shrinks plant and sparse-tag workloads substantially while staying close to separate compression on heterogeneous
  multi-rate rigs.</figcaption>
</figure>

<h2 id='speed'>Encode &amp; decode speed</h2>
<p>Fewer zstd frames and zero-copy body assembly (<code>write_body_from_series</code>) make
<code>decode_group().series()</code> <b>{p1h_speed:.2f}× faster</b> on 300 dense plant tags and
<b>{sp_speed:.2f}× faster</b> on 1,000 sparse tags. Because
<code>DecodedGroup.series()</code> returns a lazy read-only <code>Mapping[str, DecodedGroup]</code> view that slices
parent NumPy arrays on demand, reading a single tag out of 1,000 takes <b>{sp_one_ms:.2f}&nbsp;ms</b>
(vs. {sp_all_ms:.2f}&nbsp;ms for eager dict construction and {sp_sep_ms:.2f}&nbsp;ms for 1,000 separate groups).</p>
<figure class='figure-card'>
  {speed_img}
  <figcaption><b>Rust encode &amp; decode speedup:</b> packing into one tagged group vs. compressing separately
  (time-budgeted min of ≥ 5 runs, single thread).</figcaption>
</figure>
{collapsible_table("Decode timing breakdown (effort 4, Rust, ms)", build_decode_table(rows))}

<h2 id='design'>How multi-series groups work</h2>
<ul>
  <li><b>Backward-compatible wire format (<a href='spec.html'>SPEC.md</a>):</b> header flags bit 5 (<code>0x20</code>)
  marks a tagged group and appends <code>num_series</code> (<code>uint16</code>, 1..65,535) for a 10-byte header.
  Untagged groups remain byte-for-byte unchanged.</li>
  <li><b>Series table:</b> at the start of the decompressed body, byte-planed <code>uint16</code>
  <code>series_block_counts</code> followed by unique NUL-terminated UTF-8 tags (1–255 bytes).</li>
  <li><b>Per-series time chains:</b> <code>time_starts</code> restarts at the first block of every series, so
  timestamps only need to be non-decreasing <em>within</em> each series and series may overlap freely;
  <code>group_time_step</code> still factors out common coarse ticks across all within-series increases and steps.</li>
  <li><b>O(n) shape ordering:</b> the encoder sorts series by <code>(p95, mean)</code> residual bit width (from a
  17-bin histogram, tie-broken by tag) so narrow and wide sensors cluster cleanly in the residual planes regardless of
  tag naming convention. Callers can also request <code>order="tag"</code> or <code>order="input"</code>.</li>
  <li><b>Three-part gated flush policy (efforts 1–9):</b> always flush after the series table; flush dense residual
  planes ≥ 1&nbsp;KiB; and flush at series boundaries inside residual planes when both sides are ≥ 16&nbsp;KiB so large
  unlike sensors get independent zstd Huffman tables with no wire-format change.</li>
</ul>

<h2 id='efforts'>Ordering, effort levels &amp; open issues</h2>
<p>Shape ordering (<code>order="shape"</code>, the default) consistently beats both input order and tag order on
mixed-sensor plant workloads with unit-first hierarchical tag names. At default <code>effort=4</code>, the encoder
compresses both byte-plane and bit-plane layouts and keeps the smaller frame. At non-default <code>effort=1</code> and
<code>effort=2</code>, the single-pass 1% wide-residual heuristic can pick bit planes when a mostly smooth group
contains a single high-entropy channel (e.g., UCI Appliances is +9.6% / +10.1% larger at efforts 1–2, vs. −0.9% at
effort 4). On very large multi-megabyte groups (<code>plant-mix-exc-1d</code>, 3.4M samples), encoding one tagged group
is ~{exc_slow_pct}% slower than 244 separate groups, likely due to zstd's larger <code>windowLog</code> (not yet profiled).</p>
{collapsible_table("Series ordering comparison (effort 4, size vs. compressing separately + raw tags)", build_size_table(rows))}
{collapsible_table("Efforts 1, 2, 4 comparison (size vs. compressing separately & encode times)", build_effort_table(rows))}
"""

    (OUT / "series.html").write_text(
        shell("Multi-Series Tagged Block Groups", intro, toc, body, active="series"),
        encoding="utf-8",
    )
    print(f"Wrote {OUT / 'series.html'}")


if __name__ == "__main__":
    main()
