# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Garry Boyer
"""HTML shell (inline CSS, light and dark, top nav, compare tabs, collapsible tables) and figure saving."""

import html

import matplotlib.pyplot as plt

from tslab.report.order import assert_data

plt.rcParams["svg.fonttype"] = "none"  # text stays text: smaller and crisper than PNG
plt.rcParams["svg.hashsalt"] = "signewton"  # byte-deterministic SVG clip-path IDs

SITE_NAV = [
    ("overview", "Overview", "index.html"),
    ("values", "Values", "values.html"),
    ("time", "Timestamps", "time.html"),
    ("prune", "Prune", "prune.html"),
    ("series", "Multi-Series", "series.html"),
    ("pipeline", "All Together", "pipeline.html"),
    ("spec", "Spec", "spec.html"),
    ("experiments", "Experiments", "experiments.html"),
]

CSS = """
:root{--bg:#fff;--fg:#1a1a1a;--muted:#5c6370;--line:#dde0e4;--surface:#f7f8fa;--surface-hover:#eceef2;--accent:#4c2a85;--accent-2:#2a5bd7;--accent-bg:#efeaf8;--hl:#dcefdc;--l1:#e8f3e8;--l2:#fff3cc;--l3:#ffe0cc;--l4:#ffcccc}
@media (prefers-color-scheme:dark){:root{--bg:#151618;--fg:#e8eaed;--muted:#9aa0a6;--line:#2f3237;--surface:#1e2024;--surface-hover:#282b30;--accent:#b695f8;--accent-2:#7aa2ff;--accent-bg:#2a223b;--hl:#254025;--l1:#1f2e1f;--l2:#3a3418;--l3:#40291a;--l4:#452020}}
*{box-sizing:border-box}
body{background:var(--bg);color:var(--fg);font:15px/1.58 system-ui,-apple-system,sans-serif;max-width:1200px;margin:0 auto;padding:0 20px 56px}
a{color:var(--accent-2);text-decoration:none}a:hover{text-decoration:underline}
header.site-header{display:flex;flex-wrap:wrap;align-items:center;justify-content:space-between;gap:12px;padding:14px 0;margin-bottom:20px;border-bottom:1px solid var(--line)}
header.site-header .brand{font-weight:700;font-size:17px;color:var(--fg);letter-spacing:-0.02em}
header.site-header .brand:hover{text-decoration:none}
nav.site-nav{display:flex;flex-wrap:wrap;gap:4px}
nav.site-nav a{padding:5px 10px;border-radius:6px;font-size:13.5px;color:var(--muted);font-weight:500}
nav.site-nav a:hover{background:var(--surface-hover);color:var(--fg);text-decoration:none}
nav.site-nav a.active{background:var(--accent-bg);color:var(--accent);font-weight:600}
h1{font-size:28px;line-height:1.2;margin:8px 0 12px;letter-spacing:-0.02em}
h2{margin-top:38px;border-top:1px solid var(--line);padding-top:16px;font-size:20px;letter-spacing:-0.01em}
h3{margin-top:24px;font-size:16.5px}
table{border-collapse:collapse;margin:8px 0 14px;font-size:13.5px;font-variant-numeric:tabular-nums;display:block;overflow-x:auto}
th,td{border:1px solid var(--line);padding:5px 9px;text-align:right;white-space:nowrap}
th{background:var(--surface);font-weight:600}
th:first-child,td:first-child,td.l,th.l{text-align:left}
td.best{background:var(--hl);font-weight:600}
td.r1{background:var(--l1)}td.r2{background:var(--l2)}td.r3{background:var(--l3)}td.r4{background:var(--l4)}
tr.fam td:first-child{border-left:4px solid var(--c,var(--line))}
img{max-width:100%;height:auto;background:#fff;border:1px solid var(--line);border-radius:6px;display:block}
nav.toc{background:var(--surface);border:1px solid var(--line);border-radius:8px;padding:12px 16px;margin:18px 0 24px}
nav.toc h2{margin:0 0 8px;padding:0;border:0;font-size:13px;text-transform:uppercase;letter-spacing:0.05em;color:var(--muted)}
nav.toc ul{columns:2;list-style:none;padding-left:0;margin:0;font-size:14px}
nav.toc li{margin:3px 0;break-inside:avoid}
nav.toc ul ul{columns:1;padding-left:16px;font-size:13px}
@media (max-width:640px){nav.toc ul{columns:1}}
details.data-table{margin:12px 0 18px;border:1px solid var(--line);border-radius:6px;background:var(--surface)}
details.data-table>summary{cursor:pointer;padding:8px 12px;font-size:13.5px;font-weight:500;color:var(--muted);user-select:none}
details.data-table>summary:hover{color:var(--fg)}
details.data-table[open]>summary{border-bottom:1px solid var(--line);color:var(--fg)}
details.data-table>.table-wrap{padding:8px 12px;background:var(--bg);border-radius:0 0 6px 6px}
.kpi-grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(220px,1fr));gap:14px;margin:18px 0 22px}
.kpi{padding:14px 16px;border:1px solid var(--line);border-radius:8px;background:var(--surface)}
.kpi .kpi-val{font-size:24px;font-weight:700;letter-spacing:-0.02em;color:var(--accent);line-height:1.15}
.kpi .kpi-label{font-size:13.5px;font-weight:600;color:var(--fg);margin-top:4px}
.kpi .kpi-sub{font-size:12.5px;color:var(--muted);margin-top:2px;line-height:1.4}
.two-col{display:grid;grid-template-columns:repeat(auto-fit,minmax(300px,1fr));gap:16px;margin:18px 0 20px}
.pillar{padding:16px 18px;border:1px solid var(--line);border-radius:8px;background:var(--surface)}
.pillar h3{margin:0 0 6px;font-size:17px}
.pillar p{margin:0;font-size:14px;color:var(--muted);line-height:1.5}
.pillar p strong,.pillar p b{color:var(--fg)}
.card-grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(260px,1fr));gap:14px;margin:18px 0 26px}
.card{display:block;padding:15px 16px;border:1px solid var(--line);border-radius:8px;background:var(--surface);color:var(--fg);transition:border-color 0.15s}
.card:hover{border-color:var(--accent);text-decoration:none}
.card .tag{display:inline-block;font-size:11px;font-weight:600;text-transform:uppercase;letter-spacing:0.05em;color:var(--muted);margin-bottom:4px}
.card h3{margin:0 0 6px;font-size:16px;color:var(--accent)}
.card p{margin:0;font-size:13.5px;color:var(--muted);line-height:1.45}
.figure-card{margin:16px 0 24px;padding:14px;border:1px solid var(--line);border-radius:8px;background:var(--surface)}
.figure-card figcaption{margin-top:8px;font-size:13.5px;color:var(--muted);line-height:1.45}
.compare-box{margin:16px 0 24px;padding:14px;border:1px solid var(--line);border-radius:8px;background:var(--surface)}
.compare-bar{display:flex;flex-wrap:wrap;align-items:center;justify-content:space-between;gap:8px;margin-bottom:10px}
.compare-title{font-size:13.5px;font-weight:600;color:var(--fg)}
.compare-pills{display:flex;flex-wrap:wrap;gap:6px}
.compare-pills button{appearance:none;border:1px solid var(--line);background:var(--bg);color:var(--muted);padding:4px 11px;border-radius:999px;font-size:12.5px;font-weight:500;cursor:pointer;transition:all 0.12s}
.compare-pills button:hover{color:var(--fg);border-color:var(--accent)}
.compare-pills button.active{background:var(--accent);color:#fff;border-color:var(--accent);font-weight:600}
.compare-panel{display:none}
.compare-panel.active{display:block}
.compare-caption{margin-top:8px;font-size:13.5px;color:var(--muted);line-height:1.45}
.snippet-box{margin:14px 0 20px;border:1px solid var(--line);border-radius:8px;overflow:hidden;background:var(--surface)}
.snippet-head{padding:6px 12px;font-size:12px;font-weight:600;text-transform:uppercase;letter-spacing:0.04em;color:var(--muted);border-bottom:1px solid var(--line)}
.snippet-box pre{margin:0;border:0;border-radius:0;background:transparent;padding:10px 14px}
.callout{margin:16px 0;padding:12px 15px;border-left:3px solid var(--accent);background:var(--surface);border-radius:0 6px 6px 0;font-size:14px}
.decision-table{display:table;width:100%}
.decision-table td,.decision-table th{white-space:normal}
pre{background:var(--surface);border:1px solid var(--line);border-radius:6px;padding:12px 14px;overflow-x:auto;font-size:13px;line-height:1.45}
code{font-family:ui-monospace,SFMono-Regular,Menlo,monospace;font-size:0.9em}
pre code{font-size:13px}
blockquote{margin:12px 0;padding:8px 14px;border-left:3px solid var(--line);color:var(--muted)}
hr{border:0;border-top:1px solid var(--line);margin:24px 0}
.muted{color:var(--muted)}
"""

COMPARE_JS = """<script>
document.addEventListener('click', function(e) {
  var btn = e.target.closest('.compare-pills button');
  if (!btn) return;
  var box = btn.closest('.compare-box');
  var idx = btn.getAttribute('data-idx');
  box.querySelectorAll('.compare-pills button').forEach(function(b) {
    b.classList.toggle('active', b === btn);
    b.setAttribute('aria-pressed', b === btn ? 'true' : 'false');
  });
  box.querySelectorAll('.compare-panel').forEach(function(p) {
    p.classList.toggle('active', p.getAttribute('data-idx') === idx);
  });
});
</script>"""


def nav_bar(active=None):
    """Top navigation bar shared across every report page."""
    links = []
    for key, label, href in SITE_NAV:
        cls = " class='active'" if key == active else ""
        links.append(f"<a href='{href}'{cls}>{html.escape(label)}</a>")
    return (
        "<header class='site-header'>"
        "<a class='brand' href='index.html'>signewton</a>"
        f"<nav class='site-nav' aria-label='Site navigation'>{''.join(links)}</nav>"
        "</header>"
    )


def compare_tabs(title, items):
    """Zero-dependency in-place figure switcher.

    items: list of (pill_label, img_html, caption_html). First item is active by default.
    """
    pills = []
    panels = []
    for idx, (label, img_html, caption) in enumerate(items):
        active = " active" if idx == 0 else ""
        pressed = "true" if idx == 0 else "false"
        pills.append(
            f"<button type='button' class='{active.strip()}' data-idx='{idx}' aria-pressed='{pressed}'>"
            f"{html.escape(label)}</button>"
        )
        cap = f"<div class='compare-caption'>{caption}</div>" if caption else ""
        panels.append(f"<div class='compare-panel{active}' data-idx='{idx}'>{img_html}{cap}</div>")
    return (
        "<div class='compare-box'>"
        f"<div class='compare-bar'><span class='compare-title'>{html.escape(title)}</span>"
        f"<div class='compare-pills' role='group'>{''.join(pills)}</div></div>"
        f"{''.join(panels)}"
        "</div>"
    )


def code_snippet(title, code):
    """Render a compact copy-paste Python API snippet box."""
    return (
        "<div class='snippet-box'>"
        f"<div class='snippet-head'>{html.escape(title)}</div>"
        f"<pre><code>{html.escape(code.strip())}</code></pre>"
        "</div>"
    )


def collapsible_table(summary, table_html, open_by_default=False):
    """Wrap a data table (and optional notes) in a closed-by-default <details> block."""
    attr = " open" if open_by_default else ""
    return (
        f"<details class='data-table'{attr}>"
        f"<summary>{html.escape(summary)}</summary>"
        f"<div class='table-wrap'>{table_html}</div>"
        "</details>"
    )


def shell(title, intro, toc, body, active=None):
    """A complete page. toc: [(anchor, label, [(anchor, label), ...])]."""
    toc_html = ""
    if toc:
        items = []
        for a, lab, subs in toc:
            sub = (
                "<ul>"
                + "".join(f"<li><a href='#{sa}'>{html.escape(sl)}</a></li>" for sa, sl in subs)
                + "</ul>"
                if subs
                else ""
            )
            items.append(f"<li><a href='#{a}'>{html.escape(lab)}</a>{sub}</li>")
        toc_html = f"<nav class='toc'><h2 id='contents'>Contents</h2><ul>{''.join(items)}</ul></nav>\n"
    js = f"\n{COMPARE_JS}" if "compare-box" in body else ""
    return (
        f"<!doctype html>\n<html lang='en'><head><meta charset='utf-8'>"
        f"<meta name='viewport' content='width=device-width,initial-scale=1'><title>{html.escape(title)}</title>"
        f"<style>{CSS}</style></head><body>\n"
        f"{nav_bar(active)}\n"
        f"<h1>{html.escape(title)}</h1>\n{intro}\n"
        f"{toc_html}{body}{js}\n</body></html>\n"
    )


_SAVED = set()


def save_fig(fig, out_dir, name, alt):
    """Check that no chart is empty, write <name>.svg (once per run), and return the <img> tag."""
    assert (out_dir, name) not in _SAVED, f"two charts share the file {name}.svg"
    _SAVED.add((out_dir, name))
    assert_data(fig, name)
    fig.savefig(out_dir / f"{name}.svg", format="svg", metadata={"Date": None})
    plt.close(fig)
    return f"<img src='{name}.svg' alt='{html.escape(alt)}'>"


def clean_outputs(out_dir, patterns, keep_prefix=None):
    """Delete this script's earlier outputs (files in out_dir matching patterns) so stale charts don't pile up.
    Files starting with keep_prefix (a string or a tuple of them) belong to other scripts and are left alone.
    Only touches out_dir."""
    out_dir.mkdir(exist_ok=True)
    for pat in patterns:
        for f in out_dir.glob(pat):
            if f.is_file() and not (keep_prefix and f.name.startswith(keep_prefix)):
                f.unlink()
