"""
Builds a self-contained, offline HTML dashboard from a test folder of experiments/Test.py.

Reads <test_dir>/results.csv, the per-view metrics of every case (metrics.json) and crops the held-out
test views (input, render, foreground error) of a few key cases from inputs_vs_render.png / masks.png.
Writes <test_dir>/dashboard.html. No CDN, no external fonts: the charts are drawn as SVG in plain JS.

Usage:
    source .venv/bin/activate
    python -m experiments.evaluation_dashboard experiments/outputs/test_<DATUM>_<UHRZEIT>
    python -m experiments.evaluation_dashboard experiments/outputs/test_<DATUM>_<UHRZEIT> --open \
        --gallery masked_t0.5_ba_a1_init0_c1 plain_ba_r4_c1
"""

import argparse
import base64
import csv
import io
import json
import math
import sys
import webbrowser
from datetime import datetime
from pathlib import Path

import numpy as np
from PIL import Image

PAD = 2  # torchvision.utils.save_image default padding of the image grids
PER_VIEW = {"psnr": "psnr_fg_per_view", "ssim": "ssim_fg_per_view", "lpips": "lpips_fg_per_view",
            "tokens": "tokens_kept_per_view"}
META = ["num_views", "H", "W", "tokens_total", "keep_ratio", "ply_mb", "test_views"]


def parse_value(raw):
    """CSV cell -> None, bool, float or str."""
    raw = raw.strip()
    if raw == "":
        return None
    if raw in ("True", "False"):
        return raw == "True"
    try:
        v = float(raw)
    except ValueError:
        return raw
    return v if math.isfinite(v) else None


def group_of(r):
    """Method group, derived from the parameters (not from the case name)."""
    if not r["masks"]:
        if not r["ba"]:
            return "plain"
        return "plain_ba_pnp" if r["rounds"] else "plain_ba"
    if not r["ba"]:
        return "masked"
    alpha = "a1" if (r["alpha_weight"] or 0) > 0 else "a0"
    return f"{alpha}_{'pnp' if r['init_ba_rounds'] else 'init0'}"


def load_rows(test_dir):
    with open(test_dir / "results.csv", newline="") as f:
        rows = [{k: (v if k in ("case", "status") else parse_value(v)) for k, v in r.items()}
                for r in csv.DictReader(f)]
    for r in rows:
        r["group"] = group_of(r)
        r["prior"] = "COLMAP" if r.get("sparse") else "ohne"
    return rows


def clean(v):
    """JSON-safe: NaN/inf -> None, floats rounded."""
    if isinstance(v, float):
        return round(v, 5) if math.isfinite(v) else None
    if isinstance(v, list):
        return [clean(x) for x in v]
    return v


def load_metrics(test_dir, rows):
    """Per-view arrays and a few extra scalars of every finished case, {case: metrics.json}."""
    out = {}
    for r in rows:
        path = test_dir / r["case"] / "metrics.json"
        if r["status"] == "ok" and path.exists():
            out[r["case"]] = json.loads(path.read_text())
    return out


def gallery_cases(rows, extra):
    """Best case of every group + the unmasked cases with the setting of the overall best."""
    ok = [r for r in rows if r["status"] == "ok" and r["psnr_fg_test"] is not None]
    if not ok:
        return list(extra)
    key = lambda r: r["psnr_fg_test"]  # noqa: E731
    best = max(ok, key=key)
    names = [best["case"]]
    for g in dict.fromkeys(r["group"] for r in ok):
        names.append(max((r for r in ok if r["group"] == g), key=key)["case"])
    for r in ok:
        same = r["compression"] == best["compression"] and r["prior"] == best["prior"]
        if same and not r["masks"]:
            names.append(r["case"])
    return list(dict.fromkeys([*names, *extra]))


def to_jpeg(arr, scale):
    im = Image.fromarray(arr)
    im = im.resize((round(im.width * scale), round(im.height * scale)), Image.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=82)
    return base64.b64encode(buf.getvalue()).decode()


def error_map(gt, render, fg):
    """|GT - render| in the foreground on a one-hue ramp, the background darkened. (H, W, 3) uint8."""
    err = np.abs(gt.astype(np.float32) - render.astype(np.float32)).mean(-1) / 255.0
    t = np.clip(err / 0.25, 0, 1)[..., None]  # full ramp at 25 % mean abs error
    lo, mid, hi = (np.array(c, np.float32) for c in ((25, 25, 25), (244, 114, 48), (255, 236, 200)))
    ramp = np.where(t < 0.5, lo + (mid - lo) * (t / 0.5), mid + (hi - mid) * ((t - 0.5) / 0.5))
    bg = gt.astype(np.float32).mean(-1, keepdims=True).repeat(3, -1) * 0.25
    return np.where(fg[..., None], ramp, bg).astype(np.uint8)


def crop_test_views(case_dir, m, scale):
    """{view: (gt, render, error)} as base64 JPEGs, or {} if the image grid does not match metrics.json."""
    H, W, V = m["H"], m["W"], m["num_views"]
    path = case_dir / "inputs_vs_render.png"
    if not path.exists():
        return {}
    grid = np.asarray(Image.open(path).convert("RGB"))
    if grid.shape[:2] != (2 * (H + PAD) + PAD, V * (W + PAD) + PAD):
        print(f"  skip images of {case_dir.name}: grid {grid.shape[:2]} does not match {V} x {H}x{W}")
        return {}
    mask_grid = None
    if (case_dir / "masks.png").exists():
        mask_grid = np.asarray(Image.open(case_dir / "masks.png").convert("L"))
        if mask_grid.shape != grid.shape[:2]:
            mask_grid = None
    out = {}
    for v in m.get("test_views") or []:
        x0, y1 = PAD + v * (W + PAD), PAD + (H + PAD)
        gt, render = grid[PAD:PAD + H, x0:x0 + W], grid[y1:y1 + H, x0:x0 + W]
        fg = mask_grid[y1:y1 + H, x0:x0 + W] > 127 if mask_grid is not None else np.ones((H, W), bool)
        out[v] = (to_jpeg(gt, scale), to_jpeg(render, scale), to_jpeg(error_map(gt, render, fg), scale))
    return out


def build_dashboard(test_dir, out=None, gallery=(), image_scale=0.5):
    """Writes the dashboard of one test folder, returns its path."""
    test_dir = Path(test_dir).resolve()
    if test_dir.is_file():  # path to results.csv
        test_dir = test_dir.parent
    rows = load_rows(test_dir)
    assert rows, f"no cases in {test_dir / 'results.csv'}"
    metrics = load_metrics(test_dir, rows)

    for r in rows:
        m = metrics.get(r["case"], {})
        r["ply_mb"], r["keep_ratio"] = m.get("ply_mb"), m.get("keep_ratio")
    per_view = {
        case: {k: clean(m.get(src)) for k, src in PER_VIEW.items() if m.get(src) is not None}
        for case, m in metrics.items()
    }

    # Images: the test-view inputs are the same in every case, they are stored once.
    gt, gal = {}, {}
    for case in gallery_cases(rows, gallery):
        if case not in metrics:
            print(f"  skip images of {case}: no finished case of this name")
            continue
        views = crop_test_views(test_dir / case, metrics[case], image_scale)
        for v, (g, render, err) in views.items():
            gt.setdefault(v, g)
            psnr = (metrics[case].get("psnr_fg_per_view") or [None] * (v + 1))[v]
            gal.setdefault(case, []).append({"view": v, "psnr": clean(psnr), "render": render, "err": err})

    config_path = test_dir / "config.json"
    config = json.loads(config_path.read_text()) if config_path.exists() else {}
    first = next(iter(metrics.values()), {})
    status = {}
    for r in rows:
        status[r["status"]] = status.get(r["status"], 0) + 1
    data = {
        "meta": {
            "folder": test_dir.name,
            "path": str(test_dir),
            "created": f"{datetime.now():%d.%m.%Y %H:%M}",
            "status": status,
            "num_images": len(config.get("images", [])) or first.get("num_views"),
            "holdout": config.get("holdout"),
            **{k: clean(first.get(k)) for k in META},
        },
        "rows": [{k: clean(v) for k, v in r.items()} for r in rows],
        "per_view": per_view,
        "gt": {str(v): b for v, b in gt.items()},
        "gallery": gal,
    }
    payload = json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    assert len(json.loads(payload)["rows"]) == len(rows)
    html = TEMPLATE.replace("__DATA__", payload.replace("</", "<\\/"))
    html = html.replace("__TITLE__", f"Evaluation {test_dir.name}")
    out = Path(out) if out else test_dir / "dashboard.html"
    out.write_text(html, encoding="utf-8")
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("test_dir", type=Path, help="test folder of experiments/Test.py (or its results.csv)")
    parser.add_argument("--out", type=Path, default=None, help="default: <test_dir>/dashboard.html")
    parser.add_argument("--gallery", nargs="*", default=[], help="extra cases for the image comparison")
    parser.add_argument("--image-scale", type=float, default=0.5, help="scale of the embedded test views")
    parser.add_argument("--open", action="store_true", help="open the dashboard in the browser")
    args = parser.parse_args()
    out = build_dashboard(args.test_dir, args.out, args.gallery, args.image_scale)
    print(f"dashboard: {out} ({out.stat().st_size / 1e6:.1f} MB)")
    if args.open:
        webbrowser.open(out.resolve().as_uri())
    return 0


TEMPLATE = r"""<!doctype html>
<html lang="de">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>__TITLE__</title>
<style>
:root {
  color-scheme: light;
  --page: #f9f9f9; --surface: #ffffff; --surface-2: #f3f3f3;
  --ink: #191919; --ink-2: #666666; --grid: #e7e7e7; --axis: #c2c2c2;
  --border: rgba(11,11,11,0.10);
  --c-blue: #257de0; --c-orange: #f47230; --c-aqua: #00b894; --c-yellow: #f2a600;
  --c-neutral: #a8a8a8; --c-neutral-dark: #5e5e5e;
  --good: #006c10; --bad: #c93334; --div-good: #257de0; --div-bad: #ec4647;
  --hl: rgba(37,125,224,0.08);
  --band: rgba(244,114,48,0.10);
}
@media (prefers-color-scheme: dark) {
  :root:not([data-theme="light"]) {
    color-scheme: dark;
    --page: #0b0b0b; --surface: #191919; --surface-2: #222222;
    --ink: #efefef; --ink-2: #9c9c9c; --grid: #303030; --axis: #474747;
    --border: rgba(255,255,255,0.10);
    --c-blue: #338ced; --c-orange: #e76624; --c-aqua: #00a888; --c-yellow: #d28e05;
    --c-neutral: #7a7a7a; --c-neutral-dark: #c8c8c8;
    --good: #53c556; --bad: #eb6263; --div-good: #338ced; --div-bad: #eb6263;
    --hl: rgba(51,140,237,0.14); --band: rgba(231,102,36,0.16);
  }
}
:root[data-theme="dark"] {
  color-scheme: dark;
  --page: #0b0b0b; --surface: #191919; --surface-2: #222222;
  --ink: #efefef; --ink-2: #9c9c9c; --grid: #303030; --axis: #474747;
  --border: rgba(255,255,255,0.10);
  --c-blue: #338ced; --c-orange: #e76624; --c-aqua: #00a888; --c-yellow: #d28e05;
  --c-neutral: #7a7a7a; --c-neutral-dark: #c8c8c8;
  --good: #53c556; --bad: #eb6263; --div-good: #338ced; --div-bad: #eb6263;
  --hl: rgba(51,140,237,0.14); --band: rgba(231,102,36,0.16);
}
* { box-sizing: border-box; }
html { -webkit-text-size-adjust: 100%; overflow-y: scroll; }  /* feste Breite: Diagramme werden nicht nachträglich zu breit */
body { margin: 0; background: var(--page); color: var(--ink);
  font: 14px/1.5 system-ui, -apple-system, "Segoe UI", Roboto, sans-serif; }
.mono, code { font-family: ui-monospace, "SFMono-Regular", "DejaVu Sans Mono", Menlo, monospace; font-size: 0.92em; }
.wrap { max-width: 1440px; margin: 0 auto; padding: 20px 16px 40px; }
h1 { font-size: 24px; line-height: 1.25; margin: 4px 0 4px; letter-spacing: -0.01em; }
h2 { font-size: 17px; margin: 0 0 2px; }
h3 { font-size: 15px; margin: 0 0 2px; }
p { margin: 0; }
.sub { color: var(--ink-2); font-size: 13px; }
.card { background: var(--surface); border: 1px solid var(--border); border-radius: 14px; padding: 18px; min-width: 0; }
.head { display: flex; flex-wrap: wrap; gap: 12px; justify-content: space-between; align-items: flex-start; }
.chips { display: flex; flex-wrap: wrap; gap: 6px; margin-top: 8px; }
.chip { display: inline-flex; align-items: center; gap: 6px; border: 1px solid var(--border); border-radius: 999px;
  padding: 2px 10px; font-size: 12px; color: var(--ink-2); background: var(--surface); }
.chip b { color: var(--ink); font-weight: 600; }
.chip.warn b { color: var(--bad); }
button, select, input { font: inherit; color: var(--ink); }
select, input[type=text] { background: var(--surface); border: 1px solid var(--border); border-radius: 8px; padding: 5px 8px; font-size: 13px; }
.btn { background: var(--surface); border: 1px solid var(--border); border-radius: 8px; padding: 6px 12px; cursor: pointer; font-size: 13px; }
.btn:hover { background: var(--surface-2); }
.bar { position: sticky; top: 0; z-index: 20; background: var(--page); padding: 10px 0; margin: 12px 0 14px;
  border-bottom: 1px solid var(--border); }
.bar-inner { display: flex; flex-wrap: wrap; gap: 10px 16px; align-items: center; justify-content: space-between; }
.tabs { display: flex; gap: 4px; overflow-x: auto; max-width: 100%; }
.tab { border: 0; background: transparent; padding: 7px 12px; border-radius: 8px; cursor: pointer; color: var(--ink-2); white-space: nowrap; font-size: 13.5px; }
.tab:hover { background: var(--surface-2); color: var(--ink); }
.tab[aria-selected=true] { background: var(--ink); color: var(--surface); font-weight: 600; }
.filters { display: flex; flex-wrap: wrap; gap: 10px; align-items: center; }
.filters label, .ctl label { font-size: 12px; color: var(--ink-2); display: inline-flex; gap: 6px; align-items: center; }
.ctl { display: flex; flex-wrap: wrap; gap: 10px; align-items: center; }
.kpis { display: grid; grid-template-columns: repeat(auto-fit, minmax(230px, 1fr)); gap: 12px; }
.kpi .lbl { font-size: 12px; color: var(--ink-2); text-transform: uppercase; letter-spacing: 0.04em; font-weight: 600; }
.kpi .val { font-size: 30px; font-weight: 700; letter-spacing: -0.02em; margin: 4px 0 2px; }
.kpi .det { font-size: 12.5px; color: var(--ink-2); }
.up { color: var(--good); font-weight: 600; }
.down { color: var(--bad); font-weight: 600; }
.panel { display: none; }
.panel.on { display: grid; gap: 14px; }
.grid2 { display: grid; grid-template-columns: repeat(auto-fit, minmax(min(100%, 520px), 1fr)); gap: 14px; }
.grid3 { display: grid; grid-template-columns: repeat(auto-fit, minmax(min(100%, 300px), 1fr)); gap: 14px; }
.ch-head { display: flex; flex-wrap: wrap; gap: 10px; justify-content: space-between; align-items: flex-end; margin-bottom: 10px; }
.chart-host { width: 100%; overflow-x: auto; }
svg.chart { display: block; overflow: hidden; }
svg text { fill: var(--ink-2); font-size: 11px; }
svg .t-ink { fill: var(--ink); }
svg .t-mono { font-family: ui-monospace, "SFMono-Regular", "DejaVu Sans Mono", Menlo, monospace; font-size: 10.5px; }
svg .axis-title { fill: var(--ink-2); font-size: 11.5px; font-weight: 600; }
.legend { display: flex; flex-wrap: wrap; gap: 6px 14px; margin-top: 10px; font-size: 12px; color: var(--ink-2); }
.legend .it { display: inline-flex; align-items: center; gap: 6px; cursor: pointer; user-select: none; }
.legend .it.off { opacity: 0.35; }
.legend svg { overflow: visible; }
.find { display: grid; grid-template-columns: repeat(auto-fit, minmax(min(100%, 260px), 1fr)); gap: 12px; }
.find .card { padding: 14px; }
.find .k { font-size: 12.5px; font-weight: 700; color: var(--ink-2); }
.find .v { font-size: 20px; font-weight: 700; margin: 2px 0; }
.find .d { font-size: 12.5px; color: var(--ink-2); }
.front { width: 100%; border-collapse: collapse; font-size: 12px; }
.front td, .front th { padding: 4px 6px; border-bottom: 1px solid var(--border); text-align: right; white-space: nowrap; }
.front td:first-child, .front th:first-child { text-align: left; }
.front th { color: var(--ink-2); font-weight: 600; }
.tbl-wrap { overflow: auto; max-height: 75vh; border: 1px solid var(--border); border-radius: 10px; }
table.data { border-collapse: collapse; width: 100%; font-size: 12px; font-variant-numeric: tabular-nums; }
table.data th { position: sticky; top: 0; background: var(--surface-2); z-index: 1; text-align: right; padding: 8px 8px;
  font-weight: 600; color: var(--ink-2); cursor: pointer; white-space: nowrap; user-select: none; }
table.data th:first-child { text-align: left; left: 0; z-index: 2; }
table.data td { padding: 5px 8px; text-align: right; border-top: 1px solid var(--border); white-space: nowrap; }
table.data td:first-child { text-align: left; position: sticky; left: 0; background: var(--surface); }
table.data tr:hover td { background: var(--hl); }
table.data td.best { font-weight: 700; color: var(--good); }
table.data td.na { color: var(--ink-2); opacity: 0.5; }
.badge { display: inline-block; font-size: 10.5px; font-weight: 700; border-radius: 6px; padding: 0 6px; margin-left: 6px; font-family: system-ui, sans-serif; }
.badge.ok { background: var(--hl); color: var(--ink); }
.badge.fail { background: var(--bad); color: #fff; }
.gal { display: grid; grid-template-columns: repeat(auto-fill, minmax(min(100%, 300px), 1fr)); gap: 12px; }
.gal .card { padding: 10px; }
.gal img { width: 100%; display: block; border-radius: 6px; background: #000; }
.gal .cap { font-size: 11.5px; color: var(--ink-2); margin: 6px 0 3px; display: flex; justify-content: space-between; gap: 8px; }
.gal .cap b { color: var(--ink); }
.ramp { display: inline-block; width: 120px; height: 10px; border-radius: 3px; vertical-align: middle;
  background: linear-gradient(90deg, #191919, #f47230, #ffecc8); }
details.card summary { cursor: pointer; font-weight: 700; }
.legend-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(min(100%, 300px), 1fr)); gap: 10px; margin-top: 12px; font-size: 13px; }
.legend-grid > div { background: var(--surface-2); border-radius: 10px; padding: 10px 12px; }
#tip { position: fixed; z-index: 50; pointer-events: none; background: var(--ink); color: var(--surface); border-radius: 8px;
  padding: 8px 10px; font-size: 12px; max-width: 380px; box-shadow: 0 6px 20px rgba(0,0,0,0.25); }
#tip table { border-collapse: collapse; margin-top: 4px; }
#tip td { padding: 0 10px 0 0; font-variant-numeric: tabular-nums; }
#tip .ts { opacity: 0.75; }
#err { background: var(--bad); color: #fff; padding: 10px 14px; border-radius: 10px; margin-bottom: 12px; font-weight: 600; }
.empty { color: var(--ink-2); font-size: 13px; padding: 24px; text-align: center; }
footer { margin-top: 24px; color: var(--ink-2); font-size: 12px; text-align: center; }
@media print {
  .bar, .btn, #tip { display: none !important; }
  .panel { display: grid !important; break-inside: avoid; }
  body { background: #fff; }
}
</style>
</head>
<body>
<div id="tip" hidden></div>
<div class="wrap">
  <div id="err" hidden></div>

  <header class="card head">
    <div>
      <div class="sub">ZipSplat · Testautomatisierung · Holdout-Evaluation</div>
      <h1>Evaluations-Dashboard <span class="mono" id="hFolder"></span></h1>
      <div class="chips" id="hChips"></div>
    </div>
    <div class="ctl">
      <button class="btn" id="btnTheme" type="button" title="Farbschema wechseln">Farbschema: Auto</button>
    </div>
  </header>

  <div class="bar">
    <div class="bar-inner">
      <nav class="tabs" role="tablist">
        <button class="tab" data-tab="overview" role="tab">Überblick</button>
        <button class="tab" data-tab="ablation" role="tab">Ablation</button>
        <button class="tab" data-tab="pose" role="tab">Posen &amp; Drift</button>
        <button class="tab" data-tab="views" role="tab">Pro View</button>
        <button class="tab" data-tab="images" role="tab">Bildvergleich</button>
        <button class="tab" data-tab="table" role="tab">Tabelle</button>
      </nav>
      <div class="filters">
        <label>Kompression <select id="fC"></select></label>
        <label id="fPriorWrap">Prior <select id="fPrior"></select></label>
      </div>
    </div>
  </div>

  <section class="kpis" id="kpis"></section>

  <!-- ============ ÜBERBLICK ============ -->
  <section class="panel" id="p-overview" style="margin-top:14px">
    <div class="find" id="findings"></div>
    <div class="card">
      <div class="ch-head">
        <div>
          <h2>Qualität vs. Aufwand</h2>
          <p class="sub">Jeder Punkt ist ein Fall. Die Linie verbindet die Pareto-Front (kein anderer Fall ist zugleich besser und billiger). Der eingekreiste Punkt ist der beste Fall.</p>
        </div>
        <div class="ctl">
          <label>Y <select id="pY"></select></label>
          <label>X <select id="pX"></select></label>
        </div>
      </div>
      <div class="chart-host" id="cPareto"></div>
      <div class="legend" id="legPareto"></div>
    </div>
    <div class="grid2">
      <div class="card">
        <h3>Pareto-Front</h3>
        <p class="sub" style="margin-bottom:8px">Fälle auf der Front, sortiert nach Aufwand.</p>
        <div id="tFront" style="overflow-x:auto"></div>
      </div>
      <div class="card">
        <h3>Top 15 nach PSNR Test</h3>
        <p class="sub">Gefüllter Punkt: Standard-Ausrichtung, Ring: mitbewegte Startpose („moved“).</p>
        <div class="chart-host" id="cRank"></div>
      </div>
    </div>
    <div class="card">
      <h3>Direktvergleich mit den unmaskierten Baselines</h3>
      <p class="sub" id="keySub" style="margin-bottom:8px"></p>
      <div class="grid2" id="cKey"></div>
    </div>
  </section>

  <!-- ============ ABLATION ============ -->
  <section class="panel" id="p-ablation" style="margin-top:14px">
    <div class="card">
      <div class="ch-head">
        <div>
          <h2>Faktor-Effekte (gepaarte Vergleiche)</h2>
          <p class="sub">Je Faktor alle Fallpaare, die sich <b>nur</b> in diesem Faktor unterscheiden. Ein Punkt = ein Paar, Strich = Median. Rechts davon = besser.</p>
        </div>
        <div class="ctl"><label>Metrik <select id="fxM"></select></label></div>
      </div>
      <div class="chart-host" id="cFx"></div>
    </div>
    <div class="card">
      <div class="ch-head">
        <div>
          <h2>Schwellenwert τ × Kompression</h2>
          <p class="sub">Eine Karte je maskierter Variante. Dunkler = besser (Skala über alle Karten gemeinsam).</p>
        </div>
        <div class="ctl"><label>Metrik <select id="hmM"></select></label></div>
      </div>
      <div class="grid2" id="cHeat"></div>
    </div>
    <div class="card">
      <div class="ch-head">
        <div>
          <h2>Verlauf über τ</h2>
          <p class="sub">Maskierte Varianten über den Schwellenwert, gestrichelt die unmaskierten Referenzen derselben Einstellung.</p>
        </div>
        <div class="ctl">
          <label>Kompression <select id="lnC"></select></label>
          <label>Prior <select id="lnP"></select></label>
        </div>
      </div>
      <div class="chart-host" id="cTau"></div>
      <div class="legend" id="legTau"></div>
    </div>
  </section>

  <!-- ============ POSEN ============ -->
  <section class="panel" id="p-pose" style="margin-top:14px">
    <div class="grid2">
      <div class="card">
        <h3>PSNR Test vs. Test „moved“</h3>
        <p class="sub" style="margin-bottom:8px">Über der Diagonale: Die Test-Startpose ist der Drift der Train-Kameras nicht gefolgt, die eigentliche 3D-Qualität ist höher als <code>psnr_fg_test</code> zeigt.</p>
        <div class="chart-host" id="cMoved"></div>
      </div>
      <div class="card">
        <h3>Train-Drift erklärt die Lücke</h3>
        <p class="sub" style="margin-bottom:8px">Max. Rotation der Train-Kameras durch das BA gegen den PSNR-Gewinn durch „moved“.</p>
        <div class="chart-host" id="cDrift"></div>
      </div>
      <div class="card">
        <h3>Generalisierung: Train vs. Test</h3>
        <p class="sub" style="margin-bottom:8px">Abstand zur Diagonale = Überanpassung an die Trainings-Views.</p>
        <div class="chart-host" id="cGen"></div>
      </div>
      <div class="card">
        <h3>Laufzeit je Gruppe (Median)</h3>
        <p class="sub" style="margin-bottom:8px">Aufgeteilt in unmaskierte PnP-Initialisierung (<code>time_init_s</code>) und Rest.</p>
        <div class="chart-host" id="cTime"></div>
        <h3 style="margin-top:16px">BA-VRAM je Gruppe (Median)</h3>
        <div class="chart-host" id="cMem"></div>
      </div>
    </div>
    <div class="legend" id="legPose"></div>
  </section>

  <!-- ============ PRO VIEW ============ -->
  <section class="panel" id="p-views" style="margin-top:14px">
    <div class="card">
      <div class="ch-head">
        <div>
          <h2>Qualität pro View</h2>
          <p class="sub">Vordergrund-Metrik je Kamera. Orange hinterlegt = zurückgehaltene Test-Views.</p>
        </div>
        <div class="ctl" id="pvCtl"></div>
      </div>
      <div class="chart-host" id="cPv"></div>
      <div class="legend" id="legPv"></div>
    </div>
    <div class="card">
      <h3>Behaltene Tokens pro View</h3>
      <p class="sub" style="margin-bottom:8px">Nur maskierte Fälle. Test-Views gehen nicht in den Encoder (0 Tokens).</p>
      <div class="chart-host" id="cTok"></div>
    </div>
  </section>

  <!-- ============ BILDER ============ -->
  <section class="panel" id="p-images" style="margin-top:14px">
    <div class="card">
      <div class="ch-head">
        <div>
          <h2>Test-Views: Eingabe, Render, Fehler</h2>
          <p class="sub">Render mit ausgerichteter Pose (wie <code>psnr_fg_test</code>). Fehlerkarte: mittlerer Absolutfehler im Vordergrund <span class="ramp"></span> 0 → ≥ 25 %, Hintergrund abgedunkelt.</p>
        </div>
        <div class="ctl">
          <label>Fall A <select id="gA"></select></label>
          <label>Fall B <select id="gB"></select></label>
        </div>
      </div>
      <div class="gal" id="cGal"></div>
    </div>
  </section>

  <!-- ============ TABELLE ============ -->
  <section class="panel" id="p-table" style="margin-top:14px">
    <div class="card">
      <div class="ch-head">
        <div>
          <h2>Alle Fälle (<span id="tCount"></span>)</h2>
          <p class="sub">Spaltenkopf klicken zum Sortieren. Bester Wert je Spalte grün (innerhalb der Filter).</p>
        </div>
        <div class="ctl">
          <select id="tGroup"></select>
          <input type="text" id="tSearch" placeholder="Fallname suchen …">
        </div>
      </div>
      <div class="tbl-wrap"><table class="data" id="tbl"></table></div>
    </div>
  </section>

  <details class="card" style="margin-top:14px">
    <summary>Legende &amp; Kürzel der Fallnamen</summary>
    <div class="legend-grid">
      <div><b class="mono">plain</b> vs. <b class="mono">masked</b><br>Unmaskiertes ZipSplat (Vollbild inkl. Hintergrund) vs. Vordergrund-Token-Pruning über die Objektmaske.</div>
      <div><b class="mono">t0 … t0.9</b> (Schwellenwert τ)<br>Ein Patch bleibt, wenn sein Objektanteil &gt; τ ist. <span class="mono">t0</span> behält jeden berührten Patch.</div>
      <div><b class="mono">_ba</b>, <b class="mono">r0 / r4</b><br>Bundle Adjustment (TokenBA). Unmaskiert: Anzahl alternierender PnP-Runden vor dem Joint Refinement. Fehlt <span class="mono">_ba</span>: reiner Feed-Forward-Lauf.</div>
      <div><b class="mono">a0 / a1</b> (Alpha-Loss)<br><span class="mono">a0</span>: nur RGB-L1 im Vordergrund. <span class="mono">a1</span>: zusätzlich Alpha-Loss auf dem ganzen Bild (Hintergrund → Deckkraft 0).</div>
      <div><b class="mono">init0 / init4</b><br>Startposen von MaskedTokenBA: direkt aus dem Netz (<span class="mono">init0</span>) oder aus einem vorherigen unmaskierten PnP-BA (<span class="mono">init4</span>).</div>
      <div><b class="mono">c1 / c0.5 / c0.25</b>, <b class="mono">_colmap</b><br>Kompression (Anteil der Szenen-Tokens, k-means) und ob COLMAP-Posen als Prior dienen.</div>
      <div style="grid-column: 1 / -1"><b class="mono">*_test_moved</b><br>TokenBA verankert View 0 nicht, das Koordinatensystem der Train-Kameras wandert. Bei <span class="mono">moved</span> folgt jede Test-Startpose vor der Ausrichtung der Bewegung der nächsten Train-Kamera (<span class="mono">P' = P_tr_neu · P_tr_alt⁻¹ · P_te</span>). Großer Abstand zu <span class="mono">*_test</span> = Ausrichtungsproblem, nicht schlechte Geometrie.</div>
    </div>
  </details>
  <footer id="foot"></footer>
</div>

<script>
const DATA = __DATA__;
const $ = (s) => document.querySelector(s);
const NS = 'http://www.w3.org/2000/svg';
window.addEventListener('error', (e) => showError(e.message));
function showError(msg) { const b = $('#err'); b.hidden = false; b.textContent = 'Fehler im Dashboard: ' + msg; }

/* ---------- Formatierung ---------- */
const NF = {};
function fmt(v, d = 2) {
  if (v == null || !isFinite(v)) return '—';
  return (NF[d] || (NF[d] = new Intl.NumberFormat('de-DE', { minimumFractionDigits: d, maximumFractionDigits: d }))).format(v);
}
function fmtS(v, d = 2) { return v == null || !isFinite(v) ? '—' : (v > 0 ? '+' : v < 0 ? '−' : '±') + fmt(Math.abs(v), d); }
function esc(s) { return String(s).replace(/[&<>"]/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c])); }
function css(n) { return getComputedStyle(document.documentElement).getPropertyValue(n).trim(); }
const median = (a) => { const s = [...a].sort((x, y) => x - y); const n = s.length; return n ? (n % 2 ? s[(n - 1) / 2] : (s[n / 2 - 1] + s[n / 2]) / 2) : null; };

/* ---------- Metriken & Gruppen ---------- */
const M = {
  psnr_fg_test: { l: 'PSNR Test', u: 'dB', d: 2, hi: true },
  psnr_fg_test_moved: { l: 'PSNR Test moved', u: 'dB', d: 2, hi: true },
  psnr_fg_train: { l: 'PSNR Train', u: 'dB', d: 2, hi: true },
  ssim_fg_test: { l: 'SSIM Test', u: '', d: 3, hi: true },
  lpips_fg_test: { l: 'LPIPS Test', u: '', d: 3, hi: false },
  alpha_bg: { l: 'Hintergrund-Alpha', u: '', d: 4, hi: false },
  time_s: { l: 'Laufzeit', u: 's', d: 1, hi: false },
  time_init_s: { l: 'PnP-Init-Zeit', u: 's', d: 1, hi: false },
  peak_mem_ba_gb: { l: 'BA-VRAM', u: 'GB', d: 2, hi: false },
  peak_mem_gb: { l: 'Peak-VRAM gesamt', u: 'GB', d: 2, hi: false },
  num_gaussians: { l: 'Gaussians', u: '', d: 0, hi: false, log: true },
  tokens_kept: { l: 'Behaltene Tokens', u: '', d: 0, hi: false, log: true },
  ply_mb: { l: 'PLY-Größe', u: 'MB', d: 1, hi: false, log: true },
  drift_train_deg_max: { l: 'Max. Train-Drift', u: '°', d: 2, hi: false },
  align_test_deg_mean: { l: 'Mittl. Test-Alignment', u: '°', d: 2, hi: false },
  gap_moved: { l: 'PSNR moved − Test', u: 'dB', d: 2, hi: false },
};
const ml = (k) => M[k].l + (M[k].u ? ` (${M[k].u})` : '') + (M[k].hi ? ' ↑' : ' ↓');
const fv = (k, v) => fmt(v, M[k].d) + (v != null && M[k].u ? (M[k].u === '°' ? '°' : ' ' + M[k].u) : '');
const better = (k, a, b) => (M[k].hi ? a > b : a < b);

const G = {
  plain: { l: 'Unmaskiert, ohne BA', c: '--c-neutral-dark' },
  masked: { l: 'Maskiert, ohne BA', c: '--c-neutral' },
  plain_ba: { l: 'Unmaskiert + BA (r0)', c: '--c-blue' },
  plain_ba_pnp: { l: 'Unmaskiert + BA (PnP-Runden)', c: '--c-blue', hollow: true },
  a0_init0: { l: 'Maskiert + BA · a0 · init0', c: '--c-orange' },
  a0_pnp: { l: 'Maskiert + BA · a0 · PnP-Init', c: '--c-orange', hollow: true },
  a1_init0: { l: 'Maskiert + BA · a1 · init0', c: '--c-aqua' },
  a1_pnp: { l: 'Maskiert + BA · a1 · PnP-Init', c: '--c-aqua', hollow: true },
};
const GORDER = Object.keys(G);
const MASKED_GROUPS = ['masked', 'a0_init0', 'a0_pnp', 'a1_init0', 'a1_pnp'];
const PLAIN_GROUPS = ['plain', 'plain_ba', 'plain_ba_pnp'];

const ROWS = DATA.rows;
ROWS.forEach((r) => {
  r.gap_moved = r.psnr_fg_test_moved != null && r.psnr_fg_test != null ? r.psnr_fg_test_moved - r.psnr_fg_test : null;
});
const OK = ROWS.filter((r) => r.status === 'ok');
const uniq = (a) => [...new Set(a)];
const COMPS = uniq(ROWS.map((r) => r.compression).filter((c) => c != null)).sort((a, b) => b - a);
const PRIORS = uniq(ROWS.map((r) => r.prior));
const TAUS = uniq(OK.filter((r) => r.masks).map((r) => r.threshold)).sort((a, b) => a - b);
const PRESENT = GORDER.filter((g) => ROWS.some((r) => r.group === g));

/* ---------- Zustand ---------- */
const S = {
  tab: 'overview', c: 'all', prior: 'all', px: 'time_s', py: 'psnr_fg_test', hidden: new Set(),
  fx: 'psnr_fg_test', hm: 'psnr_fg_test', lnC: null, lnP: null,
  pv: [], pvM: 'psnr', gA: null, gB: '', sort: { k: 'psnr_fg_test', dir: -1 }, q: '', tg: 'all',
};
function rowsF(ignore = [], all = false) {
  return ROWS.filter((r) => (all || r.status === 'ok')
    && (ignore.includes('compression') || S.c === 'all' || String(r.compression) === S.c)
    && (ignore.includes('prior') || S.prior === 'all' || r.prior === S.prior));
}
function bestOf(rows, k = 'psnr_fg_test') {
  let b = null;
  rows.forEach((r) => { if (r[k] != null && (b == null || better(k, r[k], b[k]))) b = r; });
  return b;
}
function refOf(r, rows) {
  const same = rows.filter((x) => !x.masks && x.compression === r.compression && x.prior === r.prior);
  return bestOf(same.filter((x) => x.ba)) || bestOf(same) || bestOf(rows.filter((x) => !x.masks));
}

/* ---------- SVG-Kern ---------- */
function E(tag, at, parent) {
  const e = document.createElementNS(NS, tag);
  for (const k in at) if (at[k] != null) e.setAttribute(k, at[k]);
  if (parent) parent.appendChild(e);
  return e;
}
function T(parent, x, y, txt, at = {}) { const t = E('text', { x, y, ...at }, parent); t.textContent = txt; return t; }
function niceStep(range, n) {
  const raw = range / Math.max(1, n); const p = Math.pow(10, Math.floor(Math.log10(raw))); const f = raw / p;
  return (f < 1.5 ? 1 : f < 3 ? 2 : f < 7 ? 5 : 10) * p;
}
function ticks(ax, n) {
  if (ax.log) {
    const out = []; const lo = Math.floor(Math.log10(ax.min)); const hi = Math.ceil(Math.log10(ax.max));
    for (let e = lo; e <= hi; e++) [1, 2, 5].forEach((m) => { const v = m * Math.pow(10, e); if (v >= ax.min && v <= ax.max) out.push(v); });
    return out;
  }
  const st = niceStep(ax.max - ax.min, n); const out = [];
  for (let v = Math.ceil(ax.min / st - 1e-9) * st; v <= ax.max + st * 1e-9; v += st) out.push(Math.abs(v) < st * 1e-9 ? 0 : v);
  return out;
}
function domain(vals, pad = 0.06, opt = {}) {
  const v = vals.filter((x) => x != null && isFinite(x) && (!opt.log || x > 0));
  if (!v.length) return { min: 0, max: 1, log: opt.log };
  let lo = Math.min(...v), hi = Math.max(...v);
  if (opt.zero) lo = Math.min(0, lo);
  if (opt.log) return { min: lo / 1.35, max: hi * 1.35, log: true };
  if (hi === lo) { hi += 1; lo -= opt.zero ? 0 : 1; }
  const p = (hi - lo) * pad;
  return { min: opt.zero && lo === 0 ? 0 : lo - p, max: hi + p };
}
function scale(ax, r0, r1) {
  if (ax.cats) {
    const step = (r1 - r0) / ax.cats.length;
    const f = (v) => r0 + (ax.cats.indexOf(v) + 0.5) * step; f.bw = Math.abs(step); return f;
  }
  if (ax.log) { const a = Math.log10(ax.min), b = Math.log10(ax.max); return (v) => r0 + (Math.log10(v) - a) / (b - a) * (r1 - r0); }
  return (v) => r0 + (v - ax.min) / (ax.max - ax.min || 1) * (r1 - r0);
}
function tickFmt(v, ax) {
  if (ax.fmt) return ax.fmt(v);
  const a = Math.abs(v);
  if (a >= 1e6) return fmt(v / 1e6, a % 1e6 ? 1 : 0) + ' M';
  if (a >= 1e4) return fmt(v / 1e3, 0) + ' k';
  if (a >= 100 || Number.isInteger(v)) return fmt(v, 0);
  const st = ax.log ? v : niceStep(ax.max - ax.min, 5);
  return fmt(v, Math.min(4, Math.max(0, -Math.floor(Math.log10(st)) + (ax.log ? 0 : 0))));
}
/* Achsenrahmen: Gitter, Ticks, Titel. Gibt Skalen und Zeichenfläche zurück. */
function frame(host, o) {
  host.innerHTML = '';
  const W = Math.max(o.minW || 300, host.clientWidth || 600), H = o.h || 360;
  const m = Object.assign({ t: 12, r: 18, b: 44, l: 58 }, o.m || {});
  const svg = E('svg', { width: W, height: H, viewBox: `0 0 ${W} ${H}`, class: 'chart', role: 'img' }, host);
  const iw = W - m.l - m.r, ih = H - m.t - m.b;
  const g = E('g', { transform: `translate(${m.l},${m.t})` }, svg);
  const grid = E('g', {}, g);
  const sx = scale(o.x, 0, iw), sy = o.y.cats ? scale(o.y, 0, ih) : scale(o.y, ih, 0);
  const gridC = css('--grid'), axC = css('--axis');
  if (o.y.cats) {
    o.y.cats.forEach((c) => T(grid, -8, sy(c) + 4, o.y.label ? o.y.label(c) : c, { 'text-anchor': 'end', class: o.y.mono ? 't-mono t-ink' : 't-ink' }));
  } else {
    ticks(o.y, Math.max(3, Math.round(ih / 55))).forEach((v) => {
      E('line', { x1: 0, x2: iw, y1: sy(v), y2: sy(v), stroke: gridC }, grid);
      T(grid, -8, sy(v) + 4, tickFmt(v, o.y), { 'text-anchor': 'end' });
    });
  }
  if (o.x.cats) {
    o.x.cats.forEach((c) => T(grid, sx(c), ih + 18, o.x.label ? o.x.label(c) : c, { 'text-anchor': 'middle' }));
  } else {
    (o.x.ticks || ticks(o.x, Math.max(3, Math.round(iw / 90)))).forEach((v) => {
      if (o.xGrid !== false) E('line', { x1: sx(v), x2: sx(v), y1: 0, y2: ih, stroke: gridC }, grid);
      T(grid, sx(v), ih + 17, tickFmt(v, o.x), { 'text-anchor': 'middle' });
    });
  }
  E('line', { x1: 0, x2: iw, y1: ih, y2: ih, stroke: axC }, grid);
  if (o.xt) T(g, iw / 2, ih + 36, o.xt, { 'text-anchor': 'middle', class: 'axis-title' });
  if (o.yt) T(g, -m.l + 12, ih / 2, o.yt, { 'text-anchor': 'middle', class: 'axis-title', transform: `rotate(-90 ${-m.l + 12} ${ih / 2})` });
  return { svg, g, sx, sy, iw, ih, m, W, H };
}

/* ---------- Tooltip ---------- */
const TIP = $('#tip');
function showTip(ev, html) {
  TIP.innerHTML = html; TIP.hidden = false;
  const r = TIP.getBoundingClientRect();
  let x = ev.clientX + 14, y = ev.clientY + 14;
  if (x + r.width > innerWidth - 8) x = ev.clientX - r.width - 14;
  if (y + r.height > innerHeight - 8) y = ev.clientY - r.height - 14;
  TIP.style.left = Math.max(4, x) + 'px'; TIP.style.top = Math.max(4, y) + 'px';
}
function hideTip() { TIP.hidden = true; }
function hover(el, fn) { el.style.cursor = 'default'; el.addEventListener('mousemove', (ev) => showTip(ev, fn())); el.addEventListener('mouseleave', hideTip); }
function rowTip(r, extra = '') {
  const line = (k) => (r[k] == null ? '' : `<tr><td class="ts">${M[k].l}</td><td>${fv(k, r[k])}</td></tr>`);
  return `<b class="mono">${esc(r.case)}</b><div class="ts">${G[r.group].l} · c = ${r.compression ?? '—'} · Prior ${r.prior}${r.masks ? ' · τ = ' + r.threshold : ''}</div>`
    + `<table>${['psnr_fg_test', 'psnr_fg_test_moved', 'psnr_fg_train', 'ssim_fg_test', 'lpips_fg_test', 'alpha_bg', 'num_gaussians', 'time_s', 'peak_mem_ba_gb', 'drift_train_deg_max'].map(line).join('')}</table>${extra}`;
}

/* ---------- Marker: Farbe = Gruppe, hohl = PnP, Raute = COLMAP ---------- */
function marker(g, x, y, r, s = 5) {
  const grp = G[r.group]; const col = css(grp.c); const surf = css('--surface');
  const at = grp.hollow ? { fill: surf, stroke: col, 'stroke-width': 2 } : { fill: col, stroke: surf, 'stroke-width': 1.5 };
  if (r.prior === 'COLMAP') { const k = s * 1.3; return E('path', { d: `M${x},${y - k}L${x + k},${y}L${x},${y + k}L${x - k},${y}Z`, ...at }, g); }
  return E('circle', { cx: x, cy: y, r: s, ...at }, g);
}
function swatch(group, prior = 'ohne') {
  const s = document.createElementNS(NS, 'svg'); s.setAttribute('width', 14); s.setAttribute('height', 14);
  marker(s, 7, 7, { group, prior }, 5); return s;
}
function groupLegend(host, groups, toggle) {
  host.innerHTML = '';
  groups.forEach((g) => {
    const it = document.createElement('span'); it.className = 'it' + (S.hidden.has(g) ? ' off' : '');
    it.appendChild(swatch(g)); it.appendChild(document.createTextNode(G[g].l));
    if (toggle) { it.title = 'Klick: ein-/ausblenden'; it.onclick = () => { S.hidden.has(g) ? S.hidden.delete(g) : S.hidden.add(g); render(); }; }
    host.appendChild(it);
  });
  if (PRIORS.includes('COLMAP')) {
    const it = document.createElement('span'); it.className = 'it';
    it.appendChild(swatch('plain', 'ohne')); it.appendChild(document.createTextNode('ohne Prior'));
    it.appendChild(swatch('plain', 'COLMAP')); it.appendChild(document.createTextNode('COLMAP-Prior'));
    host.appendChild(it);
  }
}

/* ---------- Generischer Scatter ---------- */
function scatter(host, rows, xk, yk, o = {}) {
  const pts = rows.filter((r) => r[xk] != null && r[yk] != null && !S.hidden.has(r.group) && (!M[xk].log || r[xk] > 0));
  if (!pts.length) { host.innerHTML = '<div class="empty">Keine Daten für diese Auswahl.</div>'; return; }
  const xs = pts.map((r) => r[xk]), ys = pts.map((r) => r[yk]);
  let xd = domain(xs, 0.06, { log: M[xk].log }), yd = domain(ys, 0.08);
  if (o.diag) { const lo = Math.min(xd.min, yd.min), hi = Math.max(xd.max, yd.max); xd = { min: lo, max: hi }; yd = { min: lo, max: hi }; }
  if (o.zeroLine) yd = domain([...ys, 0], 0.08);
  const f = frame(host, { h: o.h || 340, x: xd, y: yd, xt: o.xt || ml(xk), yt: o.yt || ml(yk), m: { l: 62, r: 22 } });
  const ink = css('--ink-2');
  if (o.diag) E('line', { x1: f.sx(xd.min), y1: f.sy(xd.min), x2: f.sx(xd.max), y2: f.sy(xd.max), stroke: ink, 'stroke-dasharray': '4 4' }, f.g);
  if (o.zeroLine) E('line', { x1: 0, x2: f.iw, y1: f.sy(0), y2: f.sy(0), stroke: ink, 'stroke-dasharray': '4 4' }, f.g);
  if (o.front) {
    const fr = paretoFront(pts, xk, yk);
    const d = fr.map((r, i) => {
      const x = f.sx(r[xk]), y = f.sy(r[yk]);
      if (!i) return `M${x},${y}`;
      return `H${x}V${y}`;
    }).join('');
    E('path', { d, fill: 'none', stroke: css('--ink'), 'stroke-width': 1.5, opacity: 0.55 }, f.g);
  }
  const order = [...pts].sort((a, b) => GORDER.indexOf(a.group) - GORDER.indexOf(b.group));
  order.forEach((r) => marker(f.g, f.sx(r[xk]), f.sy(r[yk]), r, 5));
  if (o.best) {
    const b = o.best; if (pts.includes(b)) {
      const x = f.sx(b[xk]), y = f.sy(b[yk]);
      E('circle', { cx: x, cy: y, r: 10, fill: 'none', stroke: css('--ink'), 'stroke-width': 1.5 }, f.g);
      const right = x < f.iw - 220;
      T(f.g, right ? x + 15 : x - 15, y - 10, b.case, { 'text-anchor': right ? 'start' : 'end', class: 't-mono t-ink', 'font-weight': 600 });
    }
  }
  // Trefferflächen größer als die Marker
  order.forEach((r) => {
    const h = E('circle', { cx: f.sx(r[xk]), cy: f.sy(r[yk]), r: 9, fill: 'transparent' }, f.g);
    hover(h, () => rowTip(r));
  });
}
function paretoFront(pts, xk, yk) {
  const s = [...pts].sort((a, b) => a[xk] - b[xk] || (better(yk, a[yk], b[yk]) ? -1 : 1));
  const out = []; let by = null;
  s.forEach((r) => { if (by == null || better(yk, r[yk], by)) { out.push(r); by = r[yk]; } });
  return out;
}

/* ---------- Horizontale Balken / Punkte ---------- */
function hbars(host, items, k, o = {}) {
  // items: [{label, row, v, color}] ; o.dot: Punktdiagramm statt Balken (für Skalen ohne Nullpunkt)
  const its = items.filter((i) => i.v != null);
  if (!its.length) { host.innerHTML = '<div class="empty">—</div>'; return; }
  const cats = its.map((i) => i.label);
  const xd = o.dot ? domain(its.map((i) => i.v), 0.25) : domain(its.map((i) => i.v), 0.12, { zero: true });
  const f = frame(host, { h: o.h || 28 * cats.length + 50, x: xd, y: { cats, mono: o.mono }, xt: o.xt ?? ml(k), m: { l: o.ml || 150, r: 54, b: 40 } });
  its.forEach((i) => {
    const y = f.sy(i.label), bh = Math.min(16, f.sy.bw * 0.62);
    let el;
    if (o.dot) {
      E('line', { x1: 0, x2: f.sx(i.v), y1: y, y2: y, stroke: css('--grid') }, f.g);
      el = marker(f.g, f.sx(i.v), y, i.row, 6);
    } else {
      const w = Math.max(1, f.sx(i.v) - f.sx(0));
      el = E('path', { d: roundBar(f.sx(0), y - bh / 2, w, bh, 4), fill: i.color || css(G[i.row.group].c) }, f.g);
    }
    T(f.g, f.sx(i.v) + 9, y + 4, fv(k, i.v), { class: 't-ink' });
    hover(el, () => rowTip(i.row));
  });
}
function roundBar(x, y, w, h, r) {
  r = Math.min(r, w / 2, h / 2);
  return `M${x},${y}H${x + w - r}Q${x + w},${y} ${x + w},${y + r}V${y + h - r}Q${x + w},${y + h} ${x + w - r},${y + h}H${x}Z`;
}

/* ---------- KPI ---------- */
function renderKpis() {
  const rows = rowsF(); const b = bestOf(rows); const host = $('#kpis');
  if (!b) { host.innerHTML = '<div class="card empty">Keine erfolgreichen Fälle in dieser Auswahl.</div>'; return; }
  const ref = refOf(b, rows);
  const pct = (a, r) => (a != null && r ? (a / r - 1) * 100 : null);
  const cls = (good) => (good ? 'up' : 'down');
  const dP = ref ? b.psnr_fg_test - ref.psnr_fg_test : null;
  const dG = ref ? pct(b.num_gaussians, ref.num_gaussians) : null;
  const sp = ref && b.time_s ? ref.time_s / b.time_s : null;
  const mem = b.peak_mem_ba_gb ?? b.peak_mem_gb, rmem = ref ? ref.peak_mem_ba_gb ?? ref.peak_mem_gb : null;
  const dM = pct(mem, rmem);
  const refName = ref ? `<span class="mono">${esc(ref.case)}</span>` : '—';
  host.innerHTML = `
  <div class="card kpi"><div class="lbl">Bester Test-PSNR</div><div class="val">${fv('psnr_fg_test', b.psnr_fg_test)}</div>
    <div class="det"><span class="mono">${esc(b.case)}</span></div>
    <div class="det"><span class="${cls(dP >= 0)}">${fmtS(dP)} dB</span> vs. ${refName} · moved ${fv('psnr_fg_test_moved', b.psnr_fg_test_moved)}</div></div>
  <div class="card kpi"><div class="lbl">Gaussians</div><div class="val">${fmt(b.num_gaussians, 0)}</div>
    <div class="det"><span class="${cls(dG <= 0)}">${fmtS(dG, 1)} %</span> vs. ${fmt(ref?.num_gaussians, 0)} der Referenz</div>
    <div class="det">${fmt(b.tokens_kept, 0)} von ${fmt(DATA.meta.tokens_total, 0)} Tokens behalten · PLY ${fv('ply_mb', b.ply_mb)}</div></div>
  <div class="card kpi"><div class="lbl">Laufzeit gesamt</div><div class="val">${fv('time_s', b.time_s)}</div>
    <div class="det"><span class="${cls(sp >= 1)}">${fmt(sp, 1)}× ${sp >= 1 ? 'schneller' : 'langsamer'}</span> als die Referenz (${fv('time_s', ref?.time_s)})</div>
    <div class="det">inkl. Encode, Masking, Decode und BA</div></div>
  <div class="card kpi"><div class="lbl">${b.peak_mem_ba_gb != null ? 'BA-VRAM (Peak)' : 'VRAM (Peak)'}</div><div class="val">${fmt(mem, 2)} GB</div>
    <div class="det"><span class="${cls(dM <= 0)}">${fmtS(dM, 1)} %</span> vs. ${fmt(rmem, 2)} GB der Referenz</div>
    <div class="det">Referenz = bester unmaskierter Fall gleicher Einstellung: ${refName}</div></div>`;
}

/* ---------- Faktor-Effekte ---------- */
const P = ['masks', 'ba', 'rounds', 'threshold', 'alpha_weight', 'init_ba_rounds', 'compression', 'prior'];
const keyOf = (r, ex) => P.filter((p) => !ex.includes(p)).map((p) => String(r[p])).join('|');
function factorDefs() {
  const mba = (r) => r.masks && r.ba;
  const F = [
    { id: 'alpha', l: 'Alpha-Loss a0 → a1', ex: ['alpha_weight'], a: (r) => mba(r) && !r.alpha_weight, b: (r) => mba(r) && r.alpha_weight > 0 },
    { id: 'init', l: 'PnP-Init init0 → init4', ex: ['init_ba_rounds'], a: (r) => mba(r) && !r.init_ba_rounds, b: (r) => mba(r) && r.init_ba_rounds > 0 },
    { id: 'ba', l: 'Maskiert: BA (a1, init0) statt ohne BA', ex: ['ba', 'rounds', 'alpha_weight', 'init_ba_rounds'], a: (r) => r.masks && !r.ba, b: (r) => r.group === 'a1_init0' },
    { id: 'mask', l: 'Maskiert (a1, init0) statt unmaskiert (BA r0)', ex: ['masks', 'threshold', 'alpha_weight', 'init_ba_rounds'], a: (r) => r.group === 'plain_ba', b: (r) => r.group === 'a1_init0' },
    { id: 'rounds', l: 'Unmaskiert: PnP-Runden r0 → r4', ex: ['rounds'], a: (r) => r.group === 'plain_ba', b: (r) => r.group === 'plain_ba_pnp' },
    { id: 'colmap', l: 'COLMAP-Prior aus → an', ex: ['prior'], ign: ['prior'], a: (r) => r.prior === 'ohne', b: (r) => r.prior === 'COLMAP' },
  ];
  COMPS.slice(1).forEach((c) => F.push({ id: 'c' + c, l: `Kompression ${COMPS[0]} → ${c}`, ex: ['compression'], ign: ['compression'], a: (r) => r.compression === COMPS[0], b: (r) => r.compression === c }));
  TAUS.slice(1).forEach((t, i) => F.push({ id: 't' + t, l: `Schwelle τ ${TAUS[i]} → ${t}`, ex: ['threshold'], a: (r) => r.masks && r.threshold === TAUS[i], b: (r) => r.masks && r.threshold === t }));
  return F;
}
function factorEffects(k) {
  return factorDefs().map((F) => {
    const rows = rowsF(F.ign || []).filter((r) => r[k] != null);
    const idx = new Map();
    rows.filter(F.a).forEach((r) => { const key = keyOf(r, F.ex); idx.has(key) ? idx.get(key).push(r) : idx.set(key, [r]); });
    const pairs = [];
    rows.filter(F.b).forEach((b) => (idx.get(keyOf(b, F.ex)) || []).forEach((a) => { if (a !== b) pairs.push({ a, b, d: b[k] - a[k] }); }));
    const sgn = M[k].hi ? 1 : -1;
    return { ...F, pairs, n: pairs.length, nb: pairs.filter((p) => p.d * sgn > 0).length, med: median(pairs.map((p) => p.d)) };
  }).filter((F) => F.n > 0);
}
function renderFx() {
  const k = S.fx; const host = $('#cFx'); const fx = factorEffects(k);
  if (!fx.length) { host.innerHTML = '<div class="empty">Keine Fallpaare in dieser Auswahl.</div>'; return; }
  const sgn = M[k].hi ? 1 : -1; // Achse: rechts = besser
  const mx = Math.max(...fx.flatMap((F) => F.pairs.map((p) => Math.abs(p.d)))) * 1.08 || 1;
  const cats = fx.map((F) => F.l);
  const f = frame(host, { h: 34 * cats.length + 56, minW: 680, x: { min: -mx, max: mx, fmt: (v) => fmtS(v * sgn, M[k].d > 2 ? 3 : M[k].d > 0 ? 1 : 0) }, y: { cats }, xt: `Δ ${M[k].l}${M[k].u ? ' (' + M[k].u + ')' : ''} · rechts = besser`, m: { l: 300, r: 190, b: 42 } });
  E('line', { x1: f.sx(0), x2: f.sx(0), y1: 0, y2: f.ih, stroke: css('--ink-2') }, f.g);
  const good = css('--div-good'), bad = css('--div-bad'), surf = css('--surface');
  fx.forEach((F) => {
    const y0 = f.sy(F.l), band = f.sy.bw * 0.6;
    F.pairs.forEach((p, i) => {
      const jit = ((i * 0.618034) % 1 - 0.5) * band;
      const v = p.d * sgn;
      const c = E('circle', { cx: f.sx(v), cy: y0 + jit, r: 4, fill: v > 0 ? good : v < 0 ? bad : css('--ink-2'), stroke: surf, 'stroke-width': 1, opacity: 0.85 }, f.g);
      hover(c, () => `<b>${esc(F.l)}</b><table><tr><td class="ts mono">${esc(p.a.case)}</td><td>${fv(k, p.a[k])}</td></tr><tr><td class="ts mono">${esc(p.b.case)}</td><td>${fv(k, p.b[k])}</td></tr><tr><td class="ts">Δ</td><td>${fmtS(p.d, M[k].d)}</td></tr></table>`);
    });
    const mv = F.med * sgn;
    E('line', { x1: f.sx(mv), x2: f.sx(mv), y1: y0 - band / 2 - 3, y2: y0 + band / 2 + 3, stroke: css('--ink'), 'stroke-width': 2.5 }, f.g);
    T(f.g, f.iw + 12, y0 - 2, `${F.nb}/${F.n} besser`, { class: 't-ink', 'font-weight': 600 });
    T(f.g, f.iw + 12, y0 + 12, `Median ${fmtS(F.med, M[k].d)}${M[k].u ? ' ' + M[k].u : ''}`);
  });
}
function renderFindings() {
  const host = $('#findings'); host.innerHTML = '';
  const q = factorEffects('psnr_fg_test'), t = factorEffects('time_s'), mem = factorEffects('peak_mem_ba_gb');
  const pick = ['mask', 'alpha', 'init', 'colmap', 'ba', 'rounds'];
  pick.map((id) => q.find((F) => F.id === id)).filter(Boolean).slice(0, 4).forEach((F) => {
    const ft = t.find((x) => x.id === F.id), fm = mem.find((x) => x.id === F.id);
    const ok = F.med > 0; const cost = [];
    if (ft && ft.med != null) cost.push(`Laufzeit ${fmtS(ft.med, 1)} s`);
    if (fm && fm.med != null) cost.push(`BA-VRAM ${fmtS(fm.med, 2)} GB`);
    const d = document.createElement('div'); d.className = 'card';
    d.innerHTML = `<div class="k">${esc(F.l)}</div><div class="v"><span class="${ok ? 'up' : 'down'}">${ok ? '▲' : '▼'} ${fmtS(F.med, 2)} dB</span></div>
      <div class="d">Median Δ PSNR Test · besser in <b>${F.nb}/${F.n}</b> Paaren${cost.length ? '<br>' + cost.join(' · ') + ' (Median)' : ''}</div>`;
    host.appendChild(d);
  });
}

/* ---------- Überblick ---------- */
function renderPareto() {
  const rows = rowsF();
  scatter($('#cPareto'), rows, S.px, S.py, { h: 420, front: true, best: bestOf(rows) });
  groupLegend($('#legPareto'), PRESENT, true);
  const fr = paretoFront(rows.filter((r) => r[S.px] != null && r[S.py] != null && !S.hidden.has(r.group)), S.px, S.py);
  const k4 = S.py === 'psnr_fg_test' ? 'psnr_fg_test_moved' : 'psnr_fg_test';
  $('#tFront').innerHTML = `<table class="front"><tr><th>Fall</th><th>${M[S.px].l}</th><th>${M[S.py].l}</th><th>${M[k4].l}</th></tr>`
    + fr.map((r) => `<tr><td><span class="mono">${esc(r.case)}</span></td><td>${fv(S.px, r[S.px])}</td><td>${fv(S.py, r[S.py])}</td><td>${fv(k4, r[k4])}</td></tr>`).join('') + '</table>';
}
function renderRank() {
  const host = $('#cRank');
  const top = rowsF().filter((r) => r.psnr_fg_test != null).sort((a, b) => b.psnr_fg_test - a.psnr_fg_test).slice(0, 15);
  if (!top.length) { host.innerHTML = '<div class="empty">—</div>'; return; }
  const cats = top.map((r) => r.case);
  const xd = domain(top.flatMap((r) => [r.psnr_fg_test, r.psnr_fg_test_moved]), 0.1);
  const f = frame(host, { h: 24 * cats.length + 50, minW: 520, x: xd, y: { cats, mono: true }, xt: 'PSNR (dB) ↑', m: { l: 255, r: 16 } });
  top.forEach((r) => {
    const y = f.sy(r.case);
    if (r.psnr_fg_test_moved != null) {
      E('line', { x1: f.sx(r.psnr_fg_test), x2: f.sx(r.psnr_fg_test_moved), y1: y, y2: y, stroke: css('--axis'), 'stroke-width': 2 }, f.g);
      E('circle', { cx: f.sx(r.psnr_fg_test_moved), cy: y, r: 5, fill: css('--surface'), stroke: css(G[r.group].c), 'stroke-width': 2 }, f.g);
    }
    E('circle', { cx: f.sx(r.psnr_fg_test), cy: y, r: 5.5, fill: css(G[r.group].c), stroke: css('--surface'), 'stroke-width': 1.5 }, f.g);
    const h = E('rect', { x: -250, y: y - f.sy.bw / 2, width: f.iw + 250, height: f.sy.bw, fill: 'transparent' }, f.g);
    hover(h, () => rowTip(r));
  });
}
function renderKey() {
  const rows = rowsF(); const b = bestOf(rows); const host = $('#cKey');
  if (!b) { host.innerHTML = ''; return; }
  const same = rows.filter((r) => r.compression === b.compression && r.prior === b.prior);
  const items = PLAIN_GROUPS.map((g) => bestOf(same.filter((r) => r.group === g))).filter(Boolean);
  if (!items.includes(b)) items.push(b);
  $('#keySub').innerHTML = `Bester Fall gegen die unmaskierten Varianten bei Kompression ${b.compression} und Prior „${b.prior}“.`;
  host.innerHTML = '';
  [['psnr_fg_test', true], ['num_gaussians', false], ['time_s', false], ['peak_mem_ba_gb', false]].map(([k, dot]) => {
    const d = document.createElement('div'); d.innerHTML = `<h3 style="font-size:13px">${ml(k)}</h3><div class="chart-host"></div>`; host.appendChild(d);
    return [k, dot, d];
  }).forEach(([k, dot, d]) => {
    hbars(d.querySelector('.chart-host'), items.map((r) => ({ label: r === b ? '★ ' + G[r.group].l : G[r.group].l, row: r, v: r[k] })), k, { dot, xt: '', ml: 190, h: 30 * items.length + 36 });
  });
}

/* ---------- Ablation ---------- */
const RAMP = ['#cce3fd', '#b6d5f8', '#9dc8f7', '#84b9f3', '#6aabf1', '#519ced', '#338ced', '#257de0', '#2370cd', '#1b64be', '#1757ac', '#0f4a96', '#0e3d7e'];
function rampAt(t) {
  t = Math.max(0, Math.min(1, t)); const p = t * (RAMP.length - 1); const i = Math.floor(p), f = p - i;
  const a = RAMP[i], b = RAMP[Math.min(i + 1, RAMP.length - 1)];
  const h = (s, o) => parseInt(s.slice(o, o + 2), 16);
  const c = [1, 3, 5].map((o) => Math.round(h(a, o) + (h(b, o) - h(a, o)) * f));
  return `rgb(${c.join(',')})`;
}
function renderHeat() {
  const k = S.hm; const host = $('#cHeat'); host.innerHTML = '';
  const rows = rowsF().filter((r) => r.masks && r[k] != null);
  if (!rows.length) { host.innerHTML = '<div class="empty">Keine maskierten Fälle in dieser Auswahl.</div>'; return; }
  const cols = []; COMPS.forEach((c) => PRIORS.forEach((p) => { if (rows.some((r) => r.compression === c && r.prior === p)) cols.push([c, p]); }));
  const vals = rows.map((r) => r[k]); const lo = Math.min(...vals), hi = Math.max(...vals);
  const good = (v) => (hi === lo ? 1 : M[k].hi ? (v - lo) / (hi - lo) : (hi - v) / (hi - lo));
  const panels = MASKED_GROUPS.filter((g) => rows.some((r) => r.group === g)).map((g) => {
    const d = document.createElement('div');
    d.innerHTML = `<h3 style="font-size:13px;display:flex;gap:6px;align-items:center"></h3><div class="chart-host"></div>`;
    d.querySelector('h3').appendChild(swatch(g)); d.querySelector('h3').appendChild(document.createTextNode(G[g].l));
    host.appendChild(d);
    return [g, d.querySelector('.chart-host')];
  });
  panels.forEach(([g, ch]) => {
    const colL = cols.map(([c, p]) => `c${c}${p === 'COLMAP' ? ' · C' : ''}`);
    const f = frame(ch, { h: 30 * TAUS.length + 50, minW: 260, x: { cats: colL }, y: { cats: TAUS.map(String), label: (t) => 'τ ' + t }, m: { l: 44, r: 6, t: 6, b: 30 } });
    f.svg.querySelectorAll('line').forEach((l) => l.remove());
    const cw = f.sx.bw, rh = f.sy.bw;
    TAUS.forEach((t) => cols.forEach(([c, p], ci) => {
      const r = rows.find((x) => x.group === g && x.threshold === t && x.compression === c && x.prior === p);
      const x = f.sx(colL[ci]) - cw / 2 + 1, y = f.sy(String(t)) - rh / 2 + 1;
      if (!r) { E('rect', { x, y, width: cw - 2, height: rh - 2, rx: 4, fill: css('--surface-2') }, f.g); return; }
      const gt = good(r[k]);
      const rc = E('rect', { x, y, width: cw - 2, height: rh - 2, rx: 4, fill: rampAt(0.05 + gt * 0.95) }, f.g);
      if (cw > 34) T(f.g, x + (cw - 2) / 2, y + (rh - 2) / 2 + 4, fmt(r[k], M[k].d > 3 ? 3 : M[k].d), { 'text-anchor': 'middle', style: `fill:${gt > 0.55 ? '#fff' : '#0b0b0b'};font-size:10.5px`, 'pointer-events': 'none' });
      hover(rc, () => rowTip(r));
    }));
  });
}
function renderTau() {
  const k = S.hm; const host = $('#cTau');
  const rows = OK.filter((r) => r.compression === S.lnC && r.prior === S.lnP);
  const ms = MASKED_GROUPS.filter((g) => rows.some((r) => r.group === g && r[k] != null));
  const refs = PLAIN_GROUPS.map((g) => rows.find((r) => r.group === g && r[k] != null)).filter(Boolean);
  if (!ms.length) { host.innerHTML = '<div class="empty">Keine maskierten Fälle für diese Einstellung.</div>'; $('#legTau').innerHTML = ''; return; }
  const all = [...rows.filter((r) => r.masks).map((r) => r[k]), ...refs.map((r) => r[k])];
  const f = frame(host, { h: 360, minW: 520, x: { min: TAUS[0] - 0.03, max: TAUS[TAUS.length - 1] + 0.03, ticks: TAUS, fmt: (v) => String(v).replace('.', ',') }, y: domain(all, 0.1), xt: 'Schwellenwert τ', yt: ml(k), m: { l: 62, r: 250 } });
  const labs = refs.map((r) => ({ r, y: f.sy(r[k]) })).sort((a, b) => a.y - b.y);
  labs.forEach((l, i) => { l.ly = i && l.y - labs[i - 1].ly < 14 ? labs[i - 1].ly + 14 : l.y; });
  labs.forEach(({ r, y, ly }) => {
    E('line', { x1: 0, x2: f.iw, y1: y, y2: y, stroke: css(G[r.group].c), 'stroke-width': 1.5, 'stroke-dasharray': '6 4' }, f.g);
    const t = T(f.g, f.iw + 8, ly + 4, `${G[r.group].l}: ${fv(k, r[k])}`); hover(t, () => rowTip(r));
  });
  ms.forEach((g) => {
    const pts = TAUS.map((t) => rows.find((r) => r.group === g && r.threshold === t)).filter((r) => r && r[k] != null);
    const col = css(G[g].c);
    E('path', { d: pts.map((r, i) => `${i ? 'L' : 'M'}${f.sx(r.threshold)},${f.sy(r[k])}`).join(''), fill: 'none', stroke: col, 'stroke-width': 2, 'stroke-dasharray': G[g].hollow ? '6 3' : null }, f.g);
    pts.forEach((r) => { marker(f.g, f.sx(r.threshold), f.sy(r[k]), r, 5); const h = E('circle', { cx: f.sx(r.threshold), cy: f.sy(r[k]), r: 9, fill: 'transparent' }, f.g); hover(h, () => rowTip(r)); });
  });
  groupLegend($('#legTau'), [...ms, ...refs.map((r) => r.group)], false);
}

/* ---------- Posen ---------- */
function renderPose() {
  const rows = rowsF().filter((r) => r.ba);
  scatter($('#cMoved'), rows, 'psnr_fg_test', 'psnr_fg_test_moved', { diag: true, h: 340 });
  scatter($('#cDrift'), rows, 'drift_train_deg_max', 'gap_moved', { zeroLine: true, h: 340, yt: 'PSNR-Gewinn durch „moved“ (dB)' });
  scatter($('#cGen'), rowsF(), 'psnr_fg_test', 'psnr_fg_train', { diag: true, h: 340 });
  const all = rowsF();
  const groups = PRESENT.filter((g) => all.some((r) => r.group === g));
  const tItems = groups.map((g) => {
    const rs = all.filter((r) => r.group === g && r.time_s != null);
    return { g, init: median(rs.map((r) => r.time_init_s || 0)), tot: median(rs.map((r) => r.time_s)), row: rs[0] };
  }).filter((i) => i.tot != null);
  const host = $('#cTime');
  if (!tItems.length) host.innerHTML = '<div class="empty">—</div>';
  else {
    const cats = tItems.map((i) => G[i.g].l);
    const f = frame(host, { h: 28 * cats.length + 50, minW: 420, x: domain(tItems.map((i) => i.tot), 0.12, { zero: true }), y: { cats }, xt: 'Laufzeit (s) ↓', m: { l: 200, r: 50 } });
    const orange = css('--c-orange'), blue = css('--c-neutral-dark');
    tItems.forEach((i) => {
      const y = f.sy(G[i.g].l), bh = Math.min(16, f.sy.bw * 0.62);
      const rest = Math.max(0, i.tot - i.init);
      const wRest = f.sx(rest) - f.sx(0), wInit = f.sx(i.tot) - f.sx(rest);
      const a = E('rect', { x: f.sx(0), y: y - bh / 2, width: Math.max(1, wRest - (i.init > 0 ? 2 : 0)), height: bh, fill: blue, rx: i.init > 0 ? 0 : 3 }, f.g);
      if (i.init > 0) E('path', { d: roundBar(f.sx(rest), y - bh / 2, Math.max(1, wInit), bh, 4), fill: orange }, f.g);
      T(f.g, f.sx(i.tot) + 8, y + 4, fv('time_s', i.tot), { class: 't-ink' });
      hover(a, () => `<b>${G[i.g].l}</b><table><tr><td class="ts">Median gesamt</td><td>${fv('time_s', i.tot)}</td></tr><tr><td class="ts">davon PnP-Init</td><td>${fv('time_s', i.init)}</td></tr></table>`);
    });
    const lg = E('g', {}, f.g);
    E('rect', { x: 0, y: f.ih + 26, width: 10, height: 10, fill: blue, rx: 2 }, lg); T(lg, 14, f.ih + 35, 'Encode/Decode/BA');
    E('rect', { x: 130, y: f.ih + 26, width: 10, height: 10, fill: orange, rx: 2 }, lg); T(lg, 144, f.ih + 35, 'PnP-Init (time_init_s)');
    f.svg.querySelectorAll('.axis-title').forEach((t) => t.setAttribute('x', f.iw - 60));
  }
  const mItems = groups.map((g) => { const rs = all.filter((r) => r.group === g && r.peak_mem_ba_gb != null); return { label: G[g].l, row: rs[0], v: median(rs.map((r) => r.peak_mem_ba_gb)) }; }).filter((i) => i.row);
  hbars($('#cMem'), mItems, 'peak_mem_ba_gb', { ml: 200, xt: 'BA-VRAM (GB) ↓' });
  groupLegend($('#legPose'), groups, true);
}

/* ---------- Pro View ---------- */
const SLOT = ['--c-blue', '--c-orange', '--c-aqua', '--c-yellow'];
function pvCases() { return S.pv.filter((c) => c && DATA.per_view[c]); }
function lineChart(host, series, key, o) {
  const V = DATA.meta.num_views || Math.max(...series.map((s) => (s.data[key] || []).length));
  const ser = series.filter((s) => s.data[key]);
  if (!ser.length) { host.innerHTML = '<div class="empty">Keine Daten pro View für diese Auswahl.</div>'; return; }
  const vals = ser.flatMap((s) => s.data[key]).filter((v) => v != null);
  const f = frame(host, { h: o.h || 320, minW: 640, x: { min: -0.5, max: V - 0.5 }, y: domain(vals, 0.08, { zero: o.zero }), xt: 'View-Index', yt: o.yt, xGrid: false, m: { l: 62, r: 16 } });
  const band = css('--band'); const tv = DATA.meta.test_views || [];
  tv.forEach((v) => E('rect', { x: f.sx(v - 0.5), y: 0, width: f.sx(v + 0.5) - f.sx(v - 0.5), height: f.ih, fill: band }, f.g));
  ser.forEach((s) => {
    let d = ''; let pen = false;
    s.data[key].forEach((v, i) => { if (v == null) { pen = false; return; } d += `${pen ? 'L' : 'M'}${f.sx(i)},${f.sy(v)}`; pen = true; });
    E('path', { d, fill: 'none', stroke: css(s.color), 'stroke-width': 2, 'stroke-linejoin': 'round' }, f.g);
  });
  const cross = E('line', { y1: 0, y2: f.ih, stroke: css('--ink-2'), 'stroke-dasharray': '3 3', visibility: 'hidden' }, f.g);
  const dots = ser.map((s) => E('circle', { r: 4, fill: css(s.color), stroke: css('--surface'), 'stroke-width': 1.5, visibility: 'hidden' }, f.g));
  const ov = E('rect', { x: 0, y: 0, width: f.iw, height: f.ih, fill: 'transparent' }, f.g);
  ov.addEventListener('mousemove', (ev) => {
    const box = ov.getBoundingClientRect(); const px = (ev.clientX - box.left) * (f.iw / box.width);
    const i = Math.max(0, Math.min(V - 1, Math.round(-0.5 + (px / f.iw) * V)));
    cross.setAttribute('x1', f.sx(i)); cross.setAttribute('x2', f.sx(i)); cross.setAttribute('visibility', 'visible');
    ser.forEach((s, j) => { const v = s.data[key][i]; if (v == null) { dots[j].setAttribute('visibility', 'hidden'); return; } dots[j].setAttribute('cx', f.sx(i)); dots[j].setAttribute('cy', f.sy(v)); dots[j].setAttribute('visibility', 'visible'); });
    showTip(ev, `<b>View ${i}</b>${tv.includes(i) ? ' · Test-View' : ''}<table>${ser.map((s) => `<tr><td class="ts mono">${esc(s.name)}</td><td>${fmt(s.data[key][i], o.d)}</td></tr>`).join('')}</table>`);
  });
  ov.addEventListener('mouseleave', () => { hideTip(); cross.setAttribute('visibility', 'hidden'); dots.forEach((d) => d.setAttribute('visibility', 'hidden')); });
}
function renderViews() {
  const ctl = $('#pvCtl');
  if (!ctl.dataset.init) {
    ctl.dataset.init = 1;
    const names = OK.map((r) => r.case).filter((c) => DATA.per_view[c]);
    const opts = (sel) => '<option value="">—</option>' + names.map((n) => `<option ${n === sel ? 'selected' : ''}>${esc(n)}</option>`).join('');
    ctl.innerHTML = `<label>Metrik <select id="pvM"><option value="psnr">PSNR ↑</option><option value="ssim">SSIM ↑</option><option value="lpips">LPIPS ↓</option></select></label>`
      + S.pv.map((c, i) => `<label>Fall ${i + 1} <select data-i="${i}" class="pvSel">${opts(c)}</select></label>`).join('');
    ctl.querySelector('#pvM').onchange = (e) => { S.pvM = e.target.value; renderViews(); };
    ctl.querySelectorAll('.pvSel').forEach((s) => { s.onchange = () => { S.pv[+s.dataset.i] = s.value; renderViews(); }; });
  }
  const series = S.pv.map((c, i) => ({ name: c, data: DATA.per_view[c] || {}, color: SLOT[i] })).filter((s) => s.name && DATA.per_view[s.name]);
  const lbl = { psnr: ['PSNR Vordergrund (dB) ↑', 2], ssim: ['SSIM Vordergrund ↑', 3], lpips: ['LPIPS Vordergrund ↓', 3] }[S.pvM];
  lineChart($('#cPv'), series, S.pvM, { yt: lbl[0], d: lbl[1] });
  lineChart($('#cTok'), series, 'tokens', { yt: 'Behaltene Tokens', d: 0, h: 240, zero: true });
  const leg = $('#legPv'); leg.innerHTML = '';
  series.forEach((s) => { const it = document.createElement('span'); it.className = 'it'; it.innerHTML = `<svg width="18" height="10"><line x1="0" x2="18" y1="5" y2="5" stroke="${css(s.color)}" stroke-width="3"/></svg><span class="mono">${esc(s.name)}</span>`; leg.appendChild(it); });
  const it = document.createElement('span'); it.className = 'it'; it.innerHTML = `<svg width="14" height="12"><rect width="14" height="12" fill="${css('--band')}"/></svg>Test-View`; leg.appendChild(it);
}

/* ---------- Bilder ---------- */
function renderImages() {
  const host = $('#cGal'); const names = Object.keys(DATA.gallery);
  if (!names.length) { host.innerHTML = '<div class="empty">Keine Bilder eingebettet (inputs_vs_render.png fehlt?).</div>'; return; }
  const fill = (sel, val, blank) => { sel.innerHTML = (blank ? '<option value="">—</option>' : '') + names.map((n) => `<option ${n === val ? 'selected' : ''}>${esc(n)}</option>`).join(''); };
  fill($('#gA'), S.gA, false); fill($('#gB'), S.gB, true);
  const A = DATA.gallery[S.gA] || [], B = S.gB ? DATA.gallery[S.gB] || [] : [];
  host.innerHTML = A.map((a) => {
    const b = B.find((x) => x.view === a.view);
    const gt = DATA.gt[String(a.view)];
    const cap = (n, p) => `<div class="cap"><span class="mono">${esc(n)}</span><b>${fmt(p, 2)} dB</b></div>`;
    return `<div class="card"><div class="cap"><b>Test-View ${a.view}</b><span>Eingabe</span></div><img loading="lazy" alt="Eingabe View ${a.view}" src="data:image/jpeg;base64,${gt}">`
      + cap(S.gA, a.psnr) + `<img loading="lazy" alt="Render A" src="data:image/jpeg;base64,${a.render}"><img loading="lazy" alt="Fehler A" style="margin-top:4px" src="data:image/jpeg;base64,${a.err}">`
      + (b ? cap(S.gB, b.psnr) + `<img loading="lazy" alt="Render B" src="data:image/jpeg;base64,${b.render}"><img loading="lazy" alt="Fehler B" style="margin-top:4px" src="data:image/jpeg;base64,${b.err}">` : '')
      + '</div>';
  }).join('');
}

/* ---------- Tabelle ---------- */
const COLS = [
  ['case', 'Fall'], ['compression', 'c'], ['prior', 'Prior'], ['psnr_fg_test', 'PSNR Test ↑'], ['psnr_fg_test_moved', 'PSNR moved ↑'],
  ['psnr_fg_train', 'PSNR Train ↑'], ['ssim_fg_test', 'SSIM ↑'], ['lpips_fg_test', 'LPIPS ↓'], ['alpha_bg', 'Alpha BG ↓'],
  ['drift_train_deg_max', 'Drift max °'], ['align_test_deg_mean', 'Align °'], ['tokens_kept', 'Tokens ↓'], ['num_gaussians', 'Gaussians ↓'],
  ['ply_mb', 'PLY MB ↓'], ['time_s', 'Zeit s ↓'], ['time_init_s', 'Init s'], ['peak_mem_ba_gb', 'BA-VRAM GB ↓'], ['peak_mem_gb', 'VRAM GB ↓'],
];
const BEST_COLS = ['psnr_fg_test', 'psnr_fg_test_moved', 'psnr_fg_train', 'ssim_fg_test', 'lpips_fg_test', 'alpha_bg', 'tokens_kept', 'num_gaussians', 'ply_mb', 'time_s', 'peak_mem_ba_gb'];
function renderTable() {
  let rows = rowsF([], true);
  if (S.tg !== 'all') rows = rows.filter((r) => r.group === S.tg);
  if (S.q) rows = rows.filter((r) => r.case.toLowerCase().includes(S.q));
  const bests = {}; BEST_COLS.forEach((k) => { const b = bestOf(rows.filter((r) => r.status === 'ok'), k); if (b) bests[k] = b[k]; });
  const { k, dir } = S.sort;
  rows.sort((a, b) => {
    const x = a[k], y = b[k];
    if (x == null && y == null) return 0; if (x == null) return 1; if (y == null) return -1;
    return (typeof x === 'string' ? x.localeCompare(y) : x - y) * dir;
  });
  $('#tCount').textContent = `${rows.length} von ${ROWS.length}`;
  const head = '<tr>' + COLS.map(([c, l]) => `<th data-k="${c}">${l}${c === k ? (dir > 0 ? ' ▲' : ' ▼') : ''}</th>`).join('') + '</tr>';
  const best = bestOf(OK);
  const body = rows.map((r) => '<tr>' + COLS.map(([c]) => {
    if (c === 'case') {
      const sw = `<svg width="12" height="12" style="vertical-align:-1px;margin-right:6px">${swatch(r.group, r.prior).innerHTML}</svg>`;
      const badge = r.status !== 'ok' ? `<span class="badge fail">${esc(r.status)}</span>` : r === best ? '<span class="badge ok">bester</span>' : '';
      return `<td>${sw}<span class="mono">${esc(r.case)}</span>${badge}</td>`;
    }
    const v = r[c];
    if (v == null) return '<td class="na">—</td>';
    if (c === 'prior') return `<td>${esc(v)}</td>`;
    if (c === 'compression') return `<td>${v}</td>`;
    return `<td class="${bests[c] === v && r.status === 'ok' ? 'best' : ''}">${fmt(v, M[c].d)}</td>`;
  }).join('') + '</tr>').join('');
  const t = $('#tbl'); t.innerHTML = `<thead>${head}</thead><tbody>${body}</tbody>`;
  t.querySelectorAll('th').forEach((th) => {
    th.onclick = () => { const c = th.dataset.k; S.sort = S.sort.k === c ? { k: c, dir: -S.sort.dir } : { k: c, dir: c === 'case' || c === 'prior' || (M[c] && !M[c].hi) ? 1 : -1 }; renderTable(); };
  });
}

/* ---------- Steuerung ---------- */
const RENDER = {
  overview: () => { renderFindings(); renderPareto(); renderRank(); renderKey(); },
  ablation: () => { renderFx(); renderHeat(); renderTau(); },
  pose: renderPose, views: renderViews, images: renderImages, table: renderTable,
};
function render() {
  try { renderKpis(); RENDER[S.tab](); } catch (e) { showError(e.message + ' (' + (e.stack || '').split('\n')[1] + ')'); throw e; }
}
function setTab(t) {
  if (!RENDER[t]) t = 'overview';
  S.tab = t;
  document.querySelectorAll('.tab').forEach((b) => b.setAttribute('aria-selected', b.dataset.tab === t));
  document.querySelectorAll('.panel').forEach((p) => p.classList.toggle('on', p.id === 'p-' + t));
  try { history.replaceState(null, '', '#' + t); } catch (e) { /* file:// ohne History */ }
  render();
}
function options(sel, list, val) { sel.innerHTML = list.map(([v, l]) => `<option value="${esc(v)}" ${String(v) === String(val) ? 'selected' : ''}>${esc(l)}</option>`).join(''); }
function initControls() {
  const meta = DATA.meta; const st = meta.status || {};
  $('#hFolder').textContent = meta.folder;
  const chip = (l, v, cls = '') => `<span class="chip ${cls}">${l} <b>${v}</b></span>`;
  $('#hChips').innerHTML = chip('Fälle', ROWS.length) + chip('ok', st.ok || 0)
    + (st.oom ? chip('oom', st.oom, 'warn') : '') + (st.failed ? chip('failed', st.failed, 'warn') : '')
    + chip('Views', meta.num_views ?? '—') + chip('Test-Views', (meta.test_views || []).length + (meta.holdout ? ` (jede ${meta.holdout}.)` : ''))
    + chip('Bild', meta.W ? `${meta.W}×${meta.H}` : '—') + chip('Kompression', COMPS.join(' / ')) + (PRIORS.includes('COLMAP') ? chip('Prior', 'ohne / COLMAP') : '');
  $('#foot').innerHTML = `Erzeugt ${meta.created} aus <span class="mono">${esc(meta.path)}/results.csv</span> · experiments/evaluation_dashboard.py`;

  options($('#fC'), [['all', 'Alle'], ...COMPS.map((c) => [String(c), String(c)])], S.c);
  options($('#fPrior'), [['all', 'Alle'], ...PRIORS.map((p) => [p, p])], S.prior);
  if (PRIORS.length < 2) $('#fPriorWrap').style.display = 'none';
  $('#fC').onchange = (e) => { S.c = e.target.value; render(); };
  $('#fPrior').onchange = (e) => { S.prior = e.target.value; render(); };

  const Y = ['psnr_fg_test', 'psnr_fg_test_moved', 'ssim_fg_test', 'lpips_fg_test', 'alpha_bg'];
  const X = ['time_s', 'num_gaussians', 'peak_mem_ba_gb', 'peak_mem_gb', 'ply_mb', 'tokens_kept'];
  options($('#pY'), Y.map((k) => [k, ml(k)]), S.py); options($('#pX'), X.map((k) => [k, ml(k)]), S.px);
  $('#pY').onchange = (e) => { S.py = e.target.value; render(); };
  $('#pX').onchange = (e) => { S.px = e.target.value; render(); };
  const FXM = ['psnr_fg_test', 'psnr_fg_test_moved', 'ssim_fg_test', 'lpips_fg_test', 'alpha_bg', 'time_s', 'peak_mem_ba_gb', 'num_gaussians'];
  options($('#fxM'), FXM.map((k) => [k, ml(k)]), S.fx); $('#fxM').onchange = (e) => { S.fx = e.target.value; render(); };
  const HM = ['psnr_fg_test', 'psnr_fg_test_moved', 'ssim_fg_test', 'lpips_fg_test', 'alpha_bg', 'time_s', 'peak_mem_ba_gb', 'num_gaussians', 'drift_train_deg_max'];
  options($('#hmM'), HM.map((k) => [k, ml(k)]), S.hm); $('#hmM').onchange = (e) => { S.hm = e.target.value; render(); };

  const best = bestOf(OK);
  S.lnC = best ? best.compression : COMPS[0]; S.lnP = best ? best.prior : PRIORS[0];
  options($('#lnC'), COMPS.map((c) => [c, c]), S.lnC); options($('#lnP'), PRIORS.map((p) => [p, p]), S.lnP);
  $('#lnC').onchange = (e) => { S.lnC = +e.target.value; render(); };
  $('#lnP').onchange = (e) => { S.lnP = e.target.value; render(); };

  const ref = best ? refOf(best, OK) : null;
  const plain = best ? OK.find((r) => r.group === 'plain' && r.compression === best.compression && r.prior === best.prior) : null;
  S.pv = [best?.case, ref?.case, plain?.case, ''].map((c) => c || '');
  const gal = Object.keys(DATA.gallery);
  S.gA = best && DATA.gallery[best.case] ? best.case : gal[0];
  S.gB = ref && DATA.gallery[ref.case] && ref.case !== S.gA ? ref.case : '';
  $('#gA').onchange = (e) => { S.gA = e.target.value; render(); };
  $('#gB').onchange = (e) => { S.gB = e.target.value; render(); };

  options($('#tGroup'), [['all', 'Gruppe: alle'], ...PRESENT.map((g) => [g, G[g].l])], S.tg);
  $('#tGroup').onchange = (e) => { S.tg = e.target.value; render(); };
  $('#tSearch').oninput = (e) => { S.q = e.target.value.trim().toLowerCase(); render(); };

  document.querySelectorAll('.tab').forEach((b) => { b.onclick = () => setTab(b.dataset.tab); });

  const themes = ['auto', 'light', 'dark'], names = { auto: 'Auto', light: 'Hell', dark: 'Dunkel' };
  let th = 'auto'; try { th = localStorage.getItem('zs-theme') || 'auto'; } catch (e) { /* kein Storage */ }
  const applyTheme = () => {
    if (th === 'auto') document.documentElement.removeAttribute('data-theme'); else document.documentElement.setAttribute('data-theme', th);
    $('#btnTheme').textContent = 'Farbschema: ' + names[th];
  };
  applyTheme();
  $('#btnTheme').onclick = () => { th = themes[(themes.indexOf(th) + 1) % 3]; try { localStorage.setItem('zs-theme', th); } catch (e) { /* egal */ } applyTheme(); render(); };
  matchMedia('(prefers-color-scheme: dark)').addEventListener('change', render);
  let rt = null; addEventListener('resize', () => { clearTimeout(rt); rt = setTimeout(render, 150); });
}
initControls();
setTab(location.hash.slice(1) || 'overview');
</script>
</body>
</html>
"""


if __name__ == "__main__":
    sys.exit(main())
