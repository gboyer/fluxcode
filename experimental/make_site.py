# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Garry Boyer
"""Generate the overview homepage (report/index.html) and rendered format spec (report/spec.html).

    cd experimental && uv run python make_site.py
"""

from __future__ import annotations

import html
import posixpath
import re
from pathlib import Path

from tslab.report.page import code_snippet, shell

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
OUT = HERE / "report"
SPEC_MD = REPO / "docs" / "SPEC.md"
GITHUB_BLOB = "https://github.com/gboyer/signewton/blob/main/"


def slugify(text: str) -> str:
    plain = re.sub(r"`([^`]*)`", r"\1", text)
    plain = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", plain)
    plain = re.sub(r"[^a-zA-Z0-9\s-]", "", plain).strip().lower()
    return re.sub(r"[\s-]+", "-", plain)


def render_inline(text: str) -> str:
    """Render inline Markdown (code, links, bold, italic) to HTML."""
    tokens: list[str] = []

    def stash(html_frag: str) -> str:
        idx = len(tokens)
        tokens.append(html_frag)
        return f"\x00TOK{idx}\x00"

    # Inline code first so nothing inside backticks is parsed further
    def repl_code(m: re.Match[str]) -> str:
        return stash(f"<code>{html.escape(m.group(1))}</code>")

    text = re.sub(r"`([^`]+)`", repl_code, text)

    # Links [label](url)
    def repl_link(m: re.Match[str]) -> str:
        label = render_inline(m.group(1))
        url = m.group(2).strip()
        if not url.startswith(("http://", "https://", "#", "/")):
            path, sep, frag = url.partition("#")
            url = GITHUB_BLOB + posixpath.normpath(f"docs/{path}") + sep + frag
        return stash(f"<a href='{html.escape(url, quote=True)}'>{label}</a>")

    text = re.sub(r"\[([^\]]+)\]\(([^)]+)\)", repl_link, text)

    escaped = html.escape(text)
    escaped = re.sub(r"\*\*([^*]+)\*\*", r"<strong>\1</strong>", escaped)
    escaped = re.sub(r"(?<!\*)\*([^*]+)\*(?!\*)", r"<em>\1</em>", escaped)

    for idx, frag in enumerate(tokens):
        escaped = escaped.replace(f"\x00TOK{idx}\x00", frag)
    return escaped


def markdown_to_html(md: str) -> tuple[str, list[tuple[str, str, list[tuple[str, str]]]]]:
    """Convert GitHub-flavored Markdown (SPEC.md) to HTML and extract a 2-level TOC."""
    lines = md.splitlines()
    out: list[str] = []
    toc: list[tuple[str, str, list[tuple[str, str]]]] = []
    used_ids: dict[str, int] = {}

    def unique_id(title: str) -> str:
        base = slugify(title) or "section"
        count = used_ids.get(base, 0)
        used_ids[base] = count + 1
        return base if count == 0 else f"{base}-{count}"

    i = 0
    n = len(lines)
    # Skip leading H1 (rendered by shell)
    if i < n and lines[i].startswith("# "):
        i += 1

    while i < n:
        line = lines[i]
        stripped = line.strip()

        if not stripped:
            i += 1
            continue

        # Fenced code block
        if stripped.startswith("```"):
            i += 1
            code_lines: list[str] = []
            while i < n and not lines[i].strip().startswith("```"):
                code_lines.append(lines[i])
                i += 1
            if i < n:
                i += 1
            out.append(f"<pre><code>{html.escape(chr(10).join(code_lines))}</code></pre>")
            continue

        # Horizontal rule
        if re.fullmatch(r"[-*_]{3,}", stripped):
            out.append("<hr>")
            i += 1
            continue

        # Headings
        hm = re.match(r"^(#{2,6})\s+(.*)$", line)
        if hm:
            level = len(hm.group(1))
            raw_title = hm.group(2).strip()
            anchor = unique_id(raw_title)
            if level == 2:
                toc.append((anchor, re.sub(r"`([^`]*)`", r"\1", raw_title), []))
            elif level == 3 and toc:
                toc[-1][2].append((anchor, re.sub(r"`([^`]*)`", r"\1", raw_title)))
            out.append(f"<h{level} id='{anchor}'>{render_inline(raw_title)}</h{level}>")
            i += 1
            continue

        # Pipe table
        if "|" in line and i + 1 < n and re.match(r"^\s*\|?[\s:|-]+\|[\s:|-]*$", lines[i + 1]):
            def split_row(row: str) -> list[str]:
                r = row.strip()
                if r.startswith("|"):
                    r = r[1:]
                if r.endswith("|"):
                    r = r[:-1]
                return [c.strip() for c in r.split("|")]

            headers = split_row(line)
            aligns_raw = split_row(lines[i + 1])
            aligns = []
            for a in aligns_raw:
                if a.startswith(":") and a.endswith(":"):
                    aligns.append(" style='text-align:center'")
                elif a.endswith(":"):
                    aligns.append(" style='text-align:right'")
                else:
                    aligns.append(" class='l'")
            i += 2
            rows: list[list[str]] = []
            while i < n and "|" in lines[i] and lines[i].strip():
                rows.append(split_row(lines[i]))
                i += 1
            th = "".join(
                f"<th{aligns[c] if c < len(aligns) else ' class=l'}>{render_inline(cell)}</th>"
                for c, cell in enumerate(headers)
            )
            trs = []
            for row in rows:
                tds = "".join(
                    f"<td{aligns[c] if c < len(aligns) else ' class=l'}>{render_inline(cell)}</td>"
                    for c, cell in enumerate(row)
                )
                trs.append(f"<tr>{tds}</tr>")
            out.append(f"<table><tr>{th}</tr>{''.join(trs)}</table>")
            continue

        # Blockquote
        if stripped.startswith(">"):
            bq_lines: list[str] = []
            while i < n and lines[i].strip().startswith(">"):
                bq_lines.append(re.sub(r"^>\s?", "", lines[i].strip()))
                i += 1
            out.append(f"<blockquote><p>{render_inline(' '.join(bq_lines))}</p></blockquote>")
            continue

        # Lists (unordered or ordered, with simple 1-level nesting)
        ul_m = re.match(r"^(\s*)[-*]\s+(.*)$", line)
        ol_m = re.match(r"^(\s*)\d+\.\s+(.*)$", line)
        if ul_m or ol_m:
            tag = "ul" if ul_m else "ol"
            base_indent = len((ul_m or ol_m).group(1))
            items: list[str] = []
            while i < n:
                cur = lines[i]
                if not cur.strip():
                    # Peek ahead: if next non-empty line continues the same list, keep going
                    j = i + 1
                    while j < n and not lines[j].strip():
                        j += 1
                    if j < n and (
                        (tag == "ul" and re.match(r"^\s*[-*]\s+", lines[j]))
                        or (tag == "ol" and re.match(r"^\s*\d+\.\s+", lines[j]))
                    ):
                        i = j
                        continue
                    break
                cur_ul = re.match(r"^(\s*)[-*]\s+(.*)$", cur)
                cur_ol = re.match(r"^(\s*)\d+\.\s+(.*)$", cur)
                if cur_ul and len(cur_ul.group(1)) > base_indent:
                    # Nested unordered sub-list
                    sub_items: list[str] = []
                    sub_indent = len(cur_ul.group(1))
                    while i < n:
                        sm = re.match(r"^(\s*)[-*]\s+(.*)$", lines[i])
                        if sm and len(sm.group(1)) >= sub_indent:
                            sub_items.append(f"<li>{render_inline(sm.group(2))}</li>")
                            i += 1
                        else:
                            break
                    if items:
                        items[-1] = items[-1][:-5] + f"<ul>{''.join(sub_items)}</ul></li>"
                    continue
                if tag == "ul" and cur_ul and len(cur_ul.group(1)) == base_indent:
                    item_lines = [cur_ul.group(2)]
                    i += 1
                    while i < n and lines[i].strip() and not re.match(r"^\s*([-*]|\d+\.)\s+", lines[i]) and not lines[i].startswith("#"):
                        item_lines.append(lines[i].strip())
                        i += 1
                    items.append(f"<li>{render_inline(' '.join(item_lines))}</li>")
                    continue
                if tag == "ol" and cur_ol and len(cur_ol.group(1)) == base_indent:
                    item_lines = [cur_ol.group(2)]
                    i += 1
                    while i < n and lines[i].strip() and not re.match(r"^\s*([-*]|\d+\.)\s+", lines[i]) and not lines[i].startswith("#"):
                        item_lines.append(lines[i].strip())
                        i += 1
                    items.append(f"<li>{render_inline(' '.join(item_lines))}</li>")
                    continue
                break
            out.append(f"<{tag}>{''.join(items)}</{tag}>")
            continue

        # Paragraph
        para_lines: list[str] = [stripped]
        i += 1
        while i < n:
            nxt = lines[i]
            ns = nxt.strip()
            if (
                not ns
                or ns.startswith(("```", "#", ">"))
                or re.fullmatch(r"[-*_]{3,}", ns)
                or re.match(r"^\s*([-*]|\d+\.)\s+", nxt)
                or ("|" in nxt and i + 1 < n and re.match(r"^\s*\|?[\s:|-]+\|[\s:|-]*$", lines[i + 1]))
            ):
                break
            para_lines.append(ns)
            i += 1
        out.append(f"<p>{render_inline(' '.join(para_lines))}</p>")

    return "\n".join(out), toc


def write_spec() -> None:
    md = SPEC_MD.read_text(encoding="utf-8")
    body, toc = markdown_to_html(md)
    intro = (
        "<p class='muted'>Rendered from "
        "<a href='https://github.com/gboyer/signewton/blob/main/docs/SPEC.md'><code>docs/SPEC.md</code></a>. "
        "See also <a href='https://github.com/gboyer/signewton/blob/main/docs/ENCODER.md'><code>ENCODER.md</code></a> "
        "and <a href='https://github.com/gboyer/signewton/blob/main/docs/TUNING.md'><code>TUNING.md</code></a>.</p>"
    )
    (OUT / "spec.html").write_text(
        shell("signewton.codec Format Specification", intro, toc, body, active="spec"),
        encoding="utf-8",
    )
    print(f"Wrote {OUT / 'spec.html'}")


def write_experiments() -> None:
    intro = """<p>Side experiments, synthetic stress tests, and applied case studies that informed the design of
<code>signewton.codec</code> and <code>signewton.prune</code>. These sit outside the main value, time, multi-series, and
cardinality benchmarks so you can dig into extreme behaviors and design history when you want to.</p>"""

    cards = """<div class='card-grid'>
<a class='card' href='codecs.html'>
  <span class='tag'>Synthetic stress tests</span>
  <h3>Synthetic &amp; Edge-Case Codec Comparison</h3>
  <p>All 34 codecs across 12 synthetic 1 kHz signals—including idealized waves (pure sines, square waves, chirps, linear
  and quadratic ramps) alongside spikes, impulses, and random walks to expose extreme behaviors like slope overload and outlier clipping.</p>
</a>
<a class='card' href='sdt.html'>
  <span class='tag'>Applied case study</span>
  <h3>Swinging-Door Historian (SDT)</h3>
  <p>Encoding swinging-door historian archives with <code>signewton.codec</code>, compared against zstd, Gorilla, resampled
  exports, and storing every scan directly.</p>
</a>
<a class='card' href='rate.html'>
  <span class='tag'>Design experiment</span>
  <h3>Rate Control</h3>
  <p>Windowed vs. fixed-rate quantize-predict-entropy experiments on mixed-regime minutes—the study behind
  <code>signewton.codec</code>'s one-shot quantization design.</p>
</a>
</div>"""

    (OUT / "experiments.html").write_text(
        shell("Experiments & Case Studies", intro, [], cards, active="experiments"),
        encoding="utf-8",
    )
    print(f"Wrote {OUT / 'experiments.html'}")


def write_overview() -> None:
    intro = f"""<p><em>Crush your signals with maximum force.</em></p>
<p>SigNewton contains two time-series libraries:
<b><code>signewton.codec</code></b> for error-bounded float64/timestamp compression and
<b><code>signewton.prune</code></b> for linear-piecewise point reduction. They can be used independently or chained
together—pruning a series first and packing the kept <code>(time, value)</code> vertices across multiple channels into
a single block group.</p>
<div class='kpi-grid'>
  <div class='kpi'>
    <div class='kpi-val'>4.03 bps (15.9×)</div>
    <div class='kpi-label'>Mean value size</div>
    <div class='kpi-sub'>Sample-weighted across 14 public families (~29M float64 samples); exact on ADC/decimal/rational grids</div>
  </div>
  <div class='kpi'>
    <div class='kpi-val'>2.5–5.0 GB/s</div>
    <div class='kpi-label'>Single-core decode (MacBook Air M3)</div>
    <div class='kpi-sub'>Rust core (<code>signewton-rs</code>) with zero-copy block groups and lazy per-tag views</div>
  </div>
  <div class='kpi'>
    <div class='kpi-val'>2–35% pts kept</div>
    <div class='kpi-label'>Linear-piecewise pruning</div>
    <div class='kpi-sub'>Depends on signal complexity (~2–4% on slow process tags, ~7–35% on denser public series; within 4–6% of DP optimum)</div>
  </div>
  <div class='kpi'>
    <div class='kpi-val'>0.3–2.8 bps</div>
    <div class='kpi-label'>Prune + multi-series codec</div>
    <div class='kpi-sub'>Bits per original 128-bit <code>(t, v)</code> sample on multi-channel PLC and smart-meter bundles</div>
  </div>
</div>
{code_snippet("Quickstart", '''import signewton.codec as sc, signewton.prune as sp

# Compress float64 values (+ optional timestamps) directly:
payload = sc.encode_group(values, times=times, block_len=1000).payload
decoded = sc.decode_group(payload)                    # .values, .times

# Or prune redundant points first, then pack multiple tagged series together:
p = sp.prune(times, values)                           # linear-piecewise vertices (2-35% kept)
bundle = sc.encode_tagged({"sensor_1": sc.SeriesInput(p.values, p.times)}).payload''')}"""

    cards = """<h2 id='explore'>Explore SigNewton</h2>
<div class='card-grid'>
<a class='card' href='values.html'>
  <span class='tag'>Value compression</span>
  <h3>Values</h3>
  <p>Multi-order delta coding, noise-floor quantization, and binary/decimal/rational/ADC grid detection across 14 public dataset families.</p>
</a>
<a class='card' href='time.html'>
  <span class='tag'>Time compression</span>
  <h3>Timestamps</h3>
  <p>GCD-factored clock grids, per-block bit-plane residuals, and grid-snapping <code>time_error</code> quantization.</p>
</a>
<a class='card' href='prune.html'>
  <span class='tag'>Cardinality reduction</span>
  <h3>Prune</h3>
  <p>Bottom-up L2 point ranking with refinement, amortized θ stopping, noise-floor gating, and <code>max_error</code> bounds.</p>
</a>
<a class='card' href='series.html'>
  <span class='tag'>Multi-series packing</span>
  <h3>Multi-Series</h3>
  <p>Tagged block groups with shape-based series ordering, gated zstd flushes, and lazy per-tag decoding.</p>
</a>
<a class='card' href='pipeline.html'>
  <span class='tag'>Combined pipeline</span>
  <h3>All Together</h3>
  <p>Chaining <code>prune</code> into multi-series <code>codec</code>: error decomposition, compounding sizes, and when not to prune.</p>
</a>
<a class='card' href='spec.html'>
  <span class='tag'>Reference</span>
  <h3>Format Specification</h3>
  <p>Normative binary wire layout and design rationale for <code>signewton.codec</code> block groups (<code>docs/SPEC.md</code>).</p>
</a>
<a class='card' href='experiments.html'>
  <span class='tag'>Deep dives</span>
  <h3>Experiments &amp; Case Studies</h3>
  <p>34-codec synthetic stress matrix, swinging-door historian (SDT) study, and rate-control experiments.</p>
</a>
</div>"""

    highlights = """<h2 id='values-overview'>Values: quantization &amp; exact grid recovery</h2>
<figure class='figure-card'>
  <a href='values.html#expo'><img src='values-hero-quant.svg' alt='Value compression on MIT-BIH ECG, IRIS Seismic, and Noisy Sine'></a>
  <figcaption>Zoomed-out overviews (left) and zoomed-in reconstructions with residuals (right) at default settings.
  MIT-BIH ECG snaps to its 0.005 mV ADC grid and decodes bit-exact; IRIS Seismic stays within 3.7×10<sup>−9</sup> m/s;
  Noisy Sine quantizes within its estimated white-noise floor.
  <a href='values.html'>Explore Values &amp; interactive B=8 / B=6 comparison &rarr;</a></figcaption>
</figure>

<h2 id='prune-overview'>Prune: linear-piecewise point reduction</h2>
<figure class='figure-card'>
  <a href='prune.html#expo'><img src='prune-hero-piecewise.svg' alt='Linear-piecewise pruning on UCI Power, UCI Hydraulic, and MIT-BIH ECG'></a>
  <figcaption>Zoomed-out overviews (left) and zoomed-in linear-piecewise fits with kept vertices and chord residuals
  (right) at default settings. Kept point counts adapt to signal complexity (9.9% on hydraulic cycles, 22.6% on 360 Hz
  ECG, 35.4% on noisy 1-min power; ~2–4% on slower hourly process tags).
  <a href='prune.html'>Explore Prune &rarr;</a></figcaption>
</figure>

<h2 id='size-vs-error'>Size vs. error across codecs on real-world data</h2>
<figure class='figure-card'>
  <a href='values.html#scatter'><img src='public-scatter.svg' alt='Real-world mean bits per sample vs mean RMSE across codecs'></a>
  <figcaption>Equal-weighted mean bits per sample vs. mean RMSE (log) across 9 public datasets. The purple curve sweeps
  <code>signewton.codec</code> from B = 6 to 16; the dark diamond marks default settings (~5.0 bits/sample, ~0.003%
  mean RMSE).
  <a href='values.html#scatter'>View full codec comparison &rarr;</a></figcaption>
</figure>

<h2 id='which-tool'>Which tool for which workload</h2>
<table class='decision-table'>
  <tr><th class='l'>Workload</th><th class='l'>Suggested setup</th><th class='l'>Observed behavior</th><th class='l'>Details</th></tr>
  <tr>
    <td class='l'><b>High-frequency waveforms</b><br><span class='muted'>Vibration, ECG, seismic, audio</span></td>
    <td class='l'><code>signewton.codec</code> only (default <code>Params()</code>)</td>
    <td class='l'>4–9 bps (7–15× smaller), 0–0.003% RMSE, 2.5–5 GB/s decode (M3)</td>
    <td class='l'><a href='values.html'>Values &rarr;</a></td>
  </tr>
  <tr>
    <td class='l'><b>Jittered IoT / host clocks</b><br><span class='muted'>Smartphone IMU, arrival timestamps</span></td>
    <td class='l'><code>Params(time_error=0.05)</code> (or <code>0.15</code> for heavy jitter)</td>
    <td class='l'>Snaps periodic jitter to a grid; leaves irregular events exact</td>
    <td class='l'><a href='time.html'>Timestamps &rarr;</a></td>
  </tr>
  <tr>
    <td class='l'><b>Slow / oversampled telemetry</b><br><span class='muted'>PLC, smart meters, SCADA, weather</span></td>
    <td class='l'><code>signewton.prune</code> &rarr; <code>signewton.codec.encode_tagged</code></td>
    <td class='l'>0.3–2.8 bits per original 128-bit <code>(t, v)</code> sample</td>
    <td class='l'><a href='pipeline.html'>All Together &rarr;</a></td>
  </tr>
  <tr>
    <td class='l'><b>Many tagged sensors / sparse archives</b><br><span class='muted'>Tens to thousands of channels</span></td>
    <td class='l'><code>signewton.codec.encode_tagged</code> (shape order, default)</td>
    <td class='l'>Up to −71% smaller on sparse tags; lazy per-tag slicing</td>
    <td class='l'><a href='series.html'>Multi-Series &rarr;</a></td>
  </tr>
</table>

<h2 id='docs'>Source &amp; documentation</h2>
<ul>
  <li><a href='https://github.com/gboyer/signewton'>GitHub repository</a> — Python package (<code>signewton</code>: <code>signewton.codec</code>, <code>signewton.prune</code>), Rust codec (<code>signewton-codec</code> / <code>signewton-rs</code>), and test suite.</li>
  <li><a href='spec.html'>Format specification</a> (<code>docs/SPEC.md</code>) — normative binary layout and design rationale.</li>
  <li><a href='https://github.com/gboyer/signewton/blob/main/docs/ENCODER.md'>Encoder design</a> (<code>docs/ENCODER.md</code>) — grid detection, noise floor, and predictor selection.</li>
  <li><a href='https://github.com/gboyer/signewton/blob/main/docs/TUNING.md'>Tuning guide</a> (<code>docs/TUNING.md</code>) — choosing <code>effort</code>, <code>noise_floor_sigma</code>, <code>time_error</code>, and grid modes.</li>
  <li><a href='https://github.com/gboyer/signewton/blob/main/docs/PERFORMANCE.md'>Performance notes</a> (<code>docs/PERFORMANCE.md</code>) — throughput measurements and architecture notes.</li>
</ul>"""

    (OUT / "index.html").write_text(
        shell("SigNewton", intro, [], cards + highlights, active="overview"),
        encoding="utf-8",
    )
    print(f"Wrote {OUT / 'index.html'}")


def main() -> None:
    OUT.mkdir(exist_ok=True)
    write_spec()
    write_experiments()
    write_overview()


if __name__ == "__main__":
    main()
