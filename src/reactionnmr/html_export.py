"""Single-file offline interactive HTML ("Viewing copy") export for a Shift Happens experiment.

``export_html(source, out_path)`` reads an experiment folder (or ``Session``), scrubs local file paths and keys with
``sharing._Scrub``, packages 1D/2D NMR spectra (with 1D margin projections for 2D maps), LC-MS chromatograms with
integrated peak tables and MS stick spectra, visual reaction scheme, structure SVGs with interactive atom coordinates,
and assignments into a gzip+base64 payload, and writes one self-contained ``.html`` file with zero external CDN
dependencies.
"""
from __future__ import annotations

import base64
import gzip
import json
from datetime import date
from html import escape
from pathlib import Path

import numpy as np

from . import assignments, lc_integration, lc_table, lcms, result_scheme, sharing, sheet, tubes
from .providers import load_settings
from .screening_workflow import saved_screen
from .store import Store

PALETTE = (
    "#2563eb", "#dc2626", "#059669", "#d97706", "#7c3aed",
    "#0891b2", "#db2777", "#65a30d", "#ea580c", "#4f46e5",
)


def _depict_svg_and_atoms(smiles: str, width: int = 240, height: int = 160) -> tuple[str, list[list[float]]]:
    """Render ``smiles`` as a clean SVG and return ``(svg_text, [[x, y], ...])`` in SVG pixel coordinates."""
    if not smiles:
        return "", []
    try:
        from rdkit import Chem
        from rdkit.Chem import rdDepictor
        from rdkit.Chem.Draw import rdMolDraw2D

        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return "", []
        rdDepictor.Compute2DCoords(mol)
        drawer = rdMolDraw2D.MolDraw2DSVG(width, height)
        opts = drawer.drawOptions()
        opts.clearBackground = False
        opts.addAtomIndices = False
        drawer.DrawMolecule(mol)
        drawer.FinishDrawing()
        svg = drawer.GetDrawingText()
        coords = []
        for idx in range(mol.GetNumAtoms()):
            pt = drawer.GetDrawCoords(idx)
            coords.append([round(float(pt.x), 1), round(float(pt.y), 1)])
        return svg, coords
    except Exception:
        return "", []


def _downsample_1d(x: np.ndarray, y: np.ndarray, max_points: int = 12000) -> tuple[list[float], list[float]]:
    n = len(x)
    if n == 0:
        return [], []
    if n > max_points:
        step = max(1, n // max_points)
        bins = n // step
        xb = x[:bins * step].reshape(bins, step)
        yb = y[:bins * step].reshape(bins, step)
        idx_max = np.argmax(np.abs(yb), axis=1)
        rows = np.arange(bins)
        x = xb[rows, idx_max]
        y = yb[rows, idx_max]
    ymax = float(np.max(np.abs(y))) or 1.0
    return [round(float(v), 4) for v in x], [round(float(v / ymax), 4) for v in y]


def _extract_2d_contours(axes: list[np.ndarray], data: np.ndarray, max_rungs: int = 6) -> dict:
    """Extract positive (and negative) 2D contour polylines via ``contourpy``."""
    import contourpy

    x_axis, y_axis = axes[0], axes[1]   # a spectrum's first axis runs along x; its data is [y, x]
    arr = np.asarray(data, dtype=float)
    sy = max(1, arr.shape[0] // 256)
    sx = max(1, arr.shape[1] // 256)
    arr = arr[::sy, ::sx]
    y_axis = y_axis[::sy]
    x_axis = x_axis[::sx]
    peak_max = float(np.nanmax(np.abs(arr))) if arr.size else 0.0
    if peak_max <= 0:
        return {"pos": [], "neg": [], "x_range": [float(x_axis.min()), float(x_axis.max())],
                "y_range": [float(y_axis.min()), float(y_axis.max())]}
    noise = float(np.nanmedian(np.abs(arr))) * 6.0
    floor = max(noise, peak_max * 0.05)
    levels = np.geomspace(floor, peak_max * 0.85, max_rungs) if floor < peak_max * 0.85 else [peak_max * 0.3]
    cg = contourpy.contour_generator(x=x_axis, y=y_axis, z=arr)
    pos, neg = [], []
    for lvl in levels:
        for line in cg.lines(float(lvl)):
            if len(line) >= 2:
                pos.append([[round(float(px), 3), round(float(py), 2)] for px, py in line[::max(1, len(line) // 60)]])
        for line in cg.lines(-float(lvl)):
            if len(line) >= 2:
                neg.append([[round(float(px), 3), round(float(py), 2)] for px, py in line[::max(1, len(line) // 60)]])
    return {
        "pos": pos[:800],
        "neg": neg[:400],
        "x_range": [round(float(x_axis.min()), 3), round(float(x_axis.max()), 3)],
        "y_range": [round(float(y_axis.min()), 2), round(float(y_axis.max()), 2)],
    }


def build_payload(source) -> dict:
    """Build the scrubbed JSON-serializable viewer payload from a ``Session`` or experiment folder ``Path``."""
    own_store = None
    if hasattr(source, "store") and hasattr(source, "path"):
        store = source.store
        folder = Path(source.path)
        session = source
    else:
        folder = Path(source)
        own_store = Store(folder)
        store = own_store
        session = None

    try:
        scrub = sharing._Scrub([str(folder)])
        analysis = (store.list("analysis") or [{}])[-1]
        title = analysis.get("name") or folder.name
        reaction = (store.list("reaction") or [{}])[-1]
        candidates = store.list("candidate")
        # the comparison and the amounts the report page reads, so the words and ratios here are the report's
        screen = saved_screen(store) if store.has("spectral-screen") else None
        amounts = tubes.current(store, screen)
        scheme = result_scheme.build(reaction, candidates, screen, amounts)
        said = {item["id"]: item for item in scheme["right"] + scheme["more"]}
        assigns = store.list("assignment")

        compounds = []
        color_by_id = {}
        names_by_id = {c["id"]: c.get("name") or c["id"] for c in candidates}
        for idx, cand in enumerate(candidates):
            if not cand.get("included", True) or not cand.get("smiles"):
                continue
            cid = cand["id"]
            color = PALETTE[idx % len(PALETTE)]
            color_by_id[cid] = color
            svg, atom_coords = _depict_svg_and_atoms(cand["smiles"])
            word, reason = said[cid]["word"] or "Not analyzed yet", said[cid]["reason"]
            c_assigns = []
            for a in assigns:
                if a.get("candidate_id") == cid:
                    c_assigns.append({
                        "experiment_id": a.get("experiment_id"),
                        "atom_ids": [int(x) for x in (a.get("atom_ids") or [])],
                        "peak": a.get("peak") or {},
                        "by": a.get("by") or "app",
                        "text": assignments.peak_text(a) if a.get("peak") else "",
                    })
            compounds.append({
                "id": cid,
                "name": cand.get("name") or cid,
                "smiles": cand.get("smiles") or "",
                "role": cand.get("role") or "",
                "word": word,
                "reason": reason,
                "color": color,
                "svg": svg,
                "atoms": atom_coords,
                "assignments": c_assigns,
            })

        def _scheme_entry(item):
            svg, _ = _depict_svg_and_atoms(item.get("smiles") or "", width=170, height=110)
            return {
                "id": item.get("id") or "",
                "name": item.get("name") or "",
                "word": item.get("word") or "",
                "ratio": item.get("ratio") or "",
                "reason": item.get("reason") or "",
                "color": color_by_id.get(item.get("id"), "#64748b"),
                "svg": svg,
            }

        scheme_out = {
            "left": [_scheme_entry(item) for item in scheme.get("left") or []],
            "right": [_scheme_entry(item) for item in scheme.get("right") or []],
            "more": [item.get("name") or "" for item in scheme.get("more") or []],
            "conditions": scheme.get("conditions") or ["", ""],
        }

        spectra_out = []
        one_d_by_iso: dict[str, tuple[list[float], list[float]]] = {}
        raw_exps = [exp for exp in store.list("experiment") if exp.get("role") == "target"]
        # Pass 1: 1D spectra first so 2D maps can reuse them for margin projections
        for exp in raw_exps:
            if int(exp.get("dimension") or 1) != 1:
                continue
            eid = exp["id"]
            isotopes = list(exp.get("isotopes") or ["1H"])
            exp_assigns = [
                {
                    "candidate_id": a.get("candidate_id"),
                    "color": color_by_id.get(a.get("candidate_id"), "#2563eb"),
                    "name": names_by_id.get(a.get("candidate_id"), ""),
                    "atom_ids": [int(x) for x in (a.get("atom_ids") or [])],
                    "peak": a.get("peak") or {},
                    "by": a.get("by") or "app",
                }
                for a in assigns if a.get("experiment_id") == eid
            ]
            try:
                if session is not None:
                    spec = session.spectrum(eid)
                    axes, data = spec["axes"], spec["data"]
                else:
                    axes = [store.read_array(ax["values_hash"]) for ax in (exp.get("axes") or []) if ax.get("values_hash")]
                    data = store.read_array(exp["data_hash"])
            except Exception:
                continue
            if axes:
                x, y = _downsample_1d(np.asarray(axes[0], dtype=float), np.asarray(data, dtype=float))
                one_d_by_iso.setdefault(isotopes[0], _downsample_1d(np.asarray(axes[0], dtype=float), np.asarray(data, dtype=float), max_points=2500))
                spectra_out.append({
                    "id": eid,
                    "name": exp.get("name") or exp.get("kind") or isotopes[0],
                    "kind": exp.get("kind") or isotopes[0],
                    "dimension": 1,
                    "isotopes": isotopes,
                    "x": x,
                    "y": y,
                    "assignments": exp_assigns,
                })

        # Pass 2: 2D spectra with 1D margin projections
        for exp in raw_exps:
            if int(exp.get("dimension") or 1) != 2:
                continue
            eid = exp["id"]
            isotopes = list(exp.get("isotopes") or ["1H", "13C"])
            exp_assigns = [
                {
                    "candidate_id": a.get("candidate_id"),
                    "color": color_by_id.get(a.get("candidate_id"), "#2563eb"),
                    "name": names_by_id.get(a.get("candidate_id"), ""),
                    "atom_ids": [int(x) for x in (a.get("atom_ids") or [])],
                    "peak": a.get("peak") or {},
                    "by": a.get("by") or "app",
                }
                for a in assigns if a.get("experiment_id") == eid
            ]
            try:
                if session is not None:
                    spec = session.spectrum(eid)
                    axes, data = spec["axes"], spec["data"]
                else:
                    axes = [store.read_array(ax["values_hash"]) for ax in (exp.get("axes") or []) if ax.get("values_hash")]
                    data = store.read_array(exp["data_hash"])
            except Exception:
                continue
            if len(axes) >= 2:
                ax0, ax1 = np.asarray(axes[0], dtype=float), np.asarray(axes[1], dtype=float)
                arr = np.asarray(data, dtype=float)
                contours = _extract_2d_contours([ax0, ax1], arr)
                top_proj = one_d_by_iso.get(isotopes[0])
                if top_proj is None:
                    top_proj = _downsample_1d(ax0, arr.max(axis=0), max_points=1200)
                side_proj = one_d_by_iso.get(isotopes[1]) if len(isotopes) > 1 else None
                if side_proj is None:
                    side_proj = _downsample_1d(ax1, arr.max(axis=1), max_points=1200)
                spectra_out.append({
                    "id": eid,
                    "name": exp.get("name") or exp.get("kind") or "2D",
                    "kind": exp.get("kind") or "2D",
                    "dimension": 2,
                    "isotopes": isotopes,
                    "contours": contours,
                    "top_trace": {"x": top_proj[0], "y": top_proj[1]},
                    "side_trace": {"x": side_proj[0], "y": side_proj[1]},
                    "assignments": exp_assigns,
                })

        # LC-MS runs with UV trace + peak table + MS stick spectra
        lc_out = []
        settings = load_settings(store)   # the reaction timepoint's run is kept with the settings, the others as records
        for run in ([dict(settings, id=sheet.SETTINGS_RUN)] if settings.get("lcms_source") else []) + store.list("lcms-run"):
            rid = run["id"]
            tx, ty, trace_label, lc_peaks = [], [], "UV", []
            loaded = lcms.saved_run(run, store.read_artifact(run["lcms_traces"]) if run.get("lcms_traces") else None)
            key = lc_table.default_key(loaded)
            if key:
                trace_label = dict(lc_table.choices(loaded)).get(key, key)
                t_arr, s_arr, _ = lc_table.trace_of(loaded, key)
                tx, ty = _downsample_1d(np.asarray(t_arr, dtype=float), np.asarray(s_arr, dtype=float), max_points=2000)
                # the chemist's saved integration of this trace, else the app's: the peaks of the LC-MS tab's table
                kept = store.list("lc-integration", id=f"{rid}|{key}")
                state = kept[-1]["value"] if kept else lc_table.automatic(rid, key, loaded)
                for row in lc_table.rows(loaded["peaks"], lc_integration.peaks(t_arr, s_arr, state, loaded["run"].get("zones"))):
                    ions = sorted((row["lc"] or {}).get("ions", []), key=lambda ion: -ion["height"])[:20]
                    lc_peaks.append({
                        "rt": round(float(row["time"]), 3), "start": round(float(row["start"]), 3), "end": round(float(row["end"]), 3),
                        "ions": [{"mz": round(float(ion["mz"]), 2), "h": round(ion["height"] / (ions[0]["height"] or 1.), 3),
                                  "pol": ion.get("polarity") or ""} for ion in ions],
                    })
            lc_out.append({
                "id": rid,
                "name": run.get("lcms_source") or "LC-MS",
                "kind": "LC-MS",
                "trace_label": trace_label,
                "dimension": 1,
                "x": tx,
                "y": ty,
                "peaks": lc_peaks,
            })

        payload = {
            "version": 2,
            "title": title,
            "headline": scheme.get("headline") or "",
            "date": date.today().isoformat(),
            "conditions": scheme.get("conditions") or ["", ""],
            "notes": scheme.get("notes") or [],
            "scheme": scheme_out,
            "compounds": compounds,
            "spectra": spectra_out,
            "lcms": lc_out,
        }
        return scrub.value(payload)
    finally:
        if own_store is not None:
            own_store.close()


_HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>{title} — Shift Happens Viewing Copy</title>
<style>
:root {{
  --bg:#f8fafc; --card:#ffffff; --ink:#0f172a; --muted:#64748b; --line:#e2e8f0; --accent:#2563eb;
}}
* {{ box-sizing:border-box; }}
body {{ margin:0; font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif; background:var(--bg); color:var(--ink); }}
header {{ background:var(--card); border-bottom:1px solid var(--line); padding:12px 20px; display:flex; align-items:center; justify-content:space-between; gap:16px; }}
header h1 {{ margin:0; font-size:17px; }}
header .sub {{ color:var(--muted); font-size:12px; margin-top:2px; }}
.tabs {{ display:flex; gap:8px; }}
.tab {{ border:1px solid var(--line); background:var(--card); color:var(--ink); padding:6px 12px; border-radius:8px; cursor:pointer; font-size:13px; font-weight:500; }}
.tab.active {{ background:var(--accent); color:#fff; border-color:var(--accent); }}
main {{ display:grid; grid-template-columns:1fr 380px; gap:14px; padding:14px; height:calc(100vh - 64px); }}
main.overview {{ display:block; overflow:auto; }}
.panel {{ background:var(--card); border:1px solid var(--line); border-radius:10px; display:flex; flex-direction:column; overflow:hidden; }}
.bar {{ display:flex; align-items:center; gap:8px; padding:8px 12px; border-bottom:1px solid var(--line); flex-wrap:wrap; }}
.bar select, .bar button {{ font-size:12px; padding:4px 10px; border:1px solid var(--line); border-radius:6px; background:#fff; cursor:pointer; }}
.bar .readout {{ margin-left:auto; font-family:ui-monospace,Consolas,monospace; font-size:12px; color:var(--muted); }}
#canvas-wrap {{ flex:1; position:relative; min-height:220px; }}
canvas {{ width:100%; height:100%; display:block; cursor:crosshair; }}
#lc-panel {{ display:none; border-top:1px solid var(--line); padding:8px 12px; background:#f8fafc; }}
#lc-peaks {{ display:flex; flex-wrap:wrap; gap:6px; margin-bottom:8px; max-height:68px; overflow:auto; }}
.lc-pill {{ font-size:11px; padding:3px 8px; border-radius:999px; border:1px solid var(--line); background:#fff; cursor:pointer; }}
.lc-pill.active {{ background:#eff6ff; border-color:var(--accent); color:#1d4ed8; font-weight:600; }}
#ms-wrap {{ height:130px; background:#fff; border:1px solid var(--line); border-radius:8px; }}
.cards {{ overflow:auto; padding:10px; display:flex; flex-direction:column; gap:10px; }}
.card {{ border:1px solid var(--line); border-radius:10px; padding:10px; background:#fff; transition:border-color .15s; }}
.card.active {{ border-color:var(--accent); box-shadow:0 0 0 2px #dbeafe; }}
.card-head {{ display:flex; align-items:center; gap:8px; cursor:pointer; }}
.dot {{ width:10px; height:10px; border-radius:50%; flex:none; }}
.cname {{ font-weight:600; font-size:13px; flex:1; }}
.badge {{ font-size:11px; padding:2px 8px; border-radius:999px; background:#f1f5f9; color:#334155; }}
.mol-wrap {{ position:relative; display:flex; justify-content:center; margin:6px 0; }}
.mol-wrap svg {{ max-width:100%; height:auto; }}
.reason {{ font-size:12px; color:var(--muted); margin:4px 0; }}
.assigns {{ display:flex; flex-wrap:wrap; gap:5px; margin-top:6px; }}
.jump {{ font-size:11px; padding:2px 7px; border-radius:999px; border:1px solid #bfdbfe; background:#eff6ff; color:#1d4ed8; cursor:pointer; text-decoration:none; }}
.jump:hover, .jump.lit {{ background:#dbeafe; border-color:#2563eb; }}
.ov-box {{ max-width:1040px; margin:0 auto; background:#fff; border:1px solid var(--line); border-radius:10px; padding:20px; }}
.scheme-row {{ display:flex; flex-wrap:wrap; align-items:center; gap:10px; padding:12px; background:#f8fafc; border:1px solid var(--line); border-radius:10px; margin:12px 0 18px; }}
.scheme-tile {{ width:175px; text-align:center; background:#fff; border:1px solid var(--line); border-radius:8px; padding:6px; }}
.scheme-tile svg {{ max-width:160px; height:auto; }}
.scheme-arrow {{ text-align:center; min-width:90px; font-size:11px; color:var(--muted); }}
.scheme-arrow .arr {{ font-size:22px; color:var(--ink); line-height:1; }}
table.res {{ width:100%; border-collapse:collapse; font-size:12px; margin-top:10px; }}
table.res th {{ text-align:left; font-size:11px; color:var(--muted); border-bottom:1px solid var(--line); padding:6px 8px; }}
table.res td {{ padding:6px 8px; border-bottom:1px solid #f1f5f9; vertical-align:top; }}
</style>
</head>
<body>
<header>
  <div>
    <h1 id="title">{title}</h1>
    <div class="sub" id="headline">Loading interactive viewing copy…</div>
  </div>
  <div class="tabs">
    <button class="tab active" id="tab-work">Spectra &amp; Structures</button>
    <button class="tab" id="tab-ov">Overview &amp; Scheme</button>
  </div>
</header>
<main id="work-view">
  <section class="panel">
    <div class="bar">
      <select id="spec-select"></select>
      <button id="btn-reset">Reset zoom</button>
      <span class="readout" id="readout">Scroll to zoom · Drag to pan</span>
    </div>
    <div id="canvas-wrap"><canvas id="plot"></canvas></div>
    <div id="lc-panel">
      <div id="lc-peaks"></div>
      <div id="ms-wrap"><canvas id="ms-plot"></canvas></div>
    </div>
  </section>
  <aside class="panel">
    <div class="bar"><strong>Structures</strong><span class="readout" id="count-label"></span></div>
    <div class="cards" id="cards"></div>
  </aside>
</main>
<main id="ov-view" class="overview" style="display:none;">
  <div class="ov-box" id="ov-body"></div>
</main>
<script id="sh-payload" type="application/octet-stream">{payload_b64}</script>
<script>
(async function() {{
  const b64 = document.getElementById("sh-payload").textContent.trim();
  const raw = Uint8Array.from(atob(b64), c => c.charCodeAt(0));
  const ds = new DecompressionStream("gzip");
  const text = await new Response(new Blob([raw]).stream().pipeThrough(ds)).text();
  const DATA = JSON.parse(text);
  // names, reasons and conditions are the chemist's or a model's text: never inserted as markup
  const esc = v => String(v ?? "").replace(/[&<>"']/g, ch => "&#" + ch.charCodeAt(0) + ";");

  document.getElementById("title").textContent = DATA.title || "Experiment";
  document.getElementById("headline").textContent = (DATA.headline || "Interactive offline viewing copy") + " · " + (DATA.date || "");

  const allSpecs = [...(DATA.spectra || []), ...(DATA.lcms || [])];
  const sel = document.getElementById("spec-select");
  allSpecs.forEach((s, i) => {{
    const opt = document.createElement("option");
    opt.value = i;
    opt.textContent = s.name + " (" + s.kind + ")";
    sel.appendChild(opt);
  }});

  let activeIdx = 0;
  let activeLcPeak = 0;
  let view = {{ x0: 0, x1: 10, y0: -0.1, y1: 1.15 }};
  let lit = {{ cid: null, atoms: new Set() }};
  let drag = null;

  const canvas = document.getElementById("plot");
  const ctx = canvas.getContext("2d");
  const msCanvas = document.getElementById("ms-plot");
  const msCtx = msCanvas.getContext("2d");
  const lcPanel = document.getElementById("lc-panel");
  const lcPeaksEl = document.getElementById("lc-peaks");
  const readout = document.getElementById("readout");
  const atomOverlays = new Map(); // cid -> Map(atomIdx -> {{outer, inner}})

  function syncAtomHalos() {{
    atomOverlays.forEach((map, cid) => {{
      map.forEach((els, idx) => {{
        const on = lit.cid === cid && lit.atoms.has(idx);
        els.outer.setAttribute("opacity", on ? "0.25" : "0");
        els.inner.setAttribute("opacity", on ? "0.85" : "0");
      }});
    }});
  }}

  function setLit(cid, atoms) {{
    lit = {{ cid: cid || null, atoms: new Set(atoms || []) }};
    syncAtomHalos();
    draw();
  }}

  function renderLcPanel() {{
    const s = allSpecs[activeIdx];
    if (!s || s.kind !== "LC-MS" || !(s.peaks && s.peaks.length)) {{
      lcPanel.style.display = "none";
      return;
    }}
    lcPanel.style.display = "block";
    lcPeaksEl.innerHTML = "";
    activeLcPeak = Math.min(activeLcPeak, s.peaks.length - 1);
    s.peaks.forEach((p, idx) => {{
      const btn = document.createElement("button");
      btn.className = "lc-pill" + (idx === activeLcPeak ? " active" : "");
      const topMz = p.ions && p.ions.length ? " · m/z " + p.ions[0].mz.toFixed(1) : "";
      btn.textContent = "RT " + p.rt.toFixed(2) + " min" + topMz;
      btn.addEventListener("click", () => {{ activeLcPeak = idx; renderLcPanel(); draw(); }});
      lcPeaksEl.appendChild(btn);
    }});
    drawMs();
  }}

  function drawMs() {{
    const s = allSpecs[activeIdx];
    if (!s || s.kind !== "LC-MS" || !s.peaks || !s.peaks[activeLcPeak]) return;
    const p = s.peaks[activeLcPeak];
    const dpr = window.devicePixelRatio || 1;
    const rect = msCanvas.getBoundingClientRect();
    msCanvas.width = Math.max(1, Math.round(rect.width * dpr));
    msCanvas.height = Math.max(1, Math.round(rect.height * dpr));
    msCtx.setTransform(dpr, 0, 0, dpr, 0, 0);
    const W = rect.width, H = rect.height, padL = 36, padR = 16, padT = 18, padB = 22;
    msCtx.clearRect(0, 0, W, H);
    const ions = p.ions || [];
    if (!ions.length) return;
    const mzs = ions.map(i => i.mz);
    const lo = Math.max(0, Math.min(...mzs) - 25), hi = Math.max(...mzs) + 25;
    const toX = v => padL + (v - lo) / (hi - lo || 1) * (W - padL - padR);
    const toY = v => (H - padB) - v * (H - padT - padB);
    msCtx.strokeStyle = "#cbd5e1"; msCtx.beginPath(); msCtx.moveTo(padL, H - padB); msCtx.lineTo(W - padR, H - padB); msCtx.stroke();
    msCtx.font = "10px ui-monospace,Consolas,monospace";
    ions.forEach((ion, idx) => {{
      const px = toX(ion.mz), py = toY(ion.h);
      msCtx.strokeStyle = ion.pol === "-" ? "#dc2626" : "#2563eb";
      msCtx.lineWidth = idx < 3 ? 1.8 : 1.1;
      msCtx.beginPath(); msCtx.moveTo(px, H - padB); msCtx.lineTo(px, py); msCtx.stroke();
      if (idx < 6) {{
        msCtx.fillStyle = "#334155";
        msCtx.fillText(ion.mz.toFixed(1) + ion.pol, px - 14, py - 4);
      }}
    }});
    msCtx.fillStyle = "#64748b";
    msCtx.fillText("MS at RT " + p.rt.toFixed(2) + " min", padL, 12);
  }}

  function resetView() {{
    const s = allSpecs[activeIdx];
    if (!s) return;
    if (s.dimension === 2 && s.contours) {{
      view = {{ x0: s.contours.x_range[1], x1: s.contours.x_range[0], y0: s.contours.y_range[1], y1: s.contours.y_range[0] }};
    }} else if (s.x && s.x.length) {{
      const mn = Math.min(...s.x), mx = Math.max(...s.x);
      view = s.kind === "LC-MS" ? {{ x0: mn, x1: mx, y0: -0.05, y1: 1.12 }} : {{ x0: mx, x1: mn, y0: -0.08, y1: 1.15 }};
    }}
    renderLcPanel();
    draw();
  }}

  function jumpTo(expId, peak) {{
    const idx = allSpecs.findIndex(s => s.id === expId);
    if (idx >= 0) {{
      activeIdx = idx;
      sel.value = idx;
      resetView();
    }}
    const s = allSpecs[activeIdx];
    if (!s || !peak) return;
    if (peak.ppm != null) {{
      const pad = (s.isotopes && s.isotopes[0] === "1H") ? 0.5 : 5.0;
      view.x0 = peak.ppm + pad;
      view.x1 = peak.ppm - pad;
      if (s.dimension === 2 && peak.ppm2 != null) {{
        const pad2 = (s.isotopes && s.isotopes[1] === "1H") ? 0.6 : 6.0;
        view.y0 = peak.ppm2 + pad2;
        view.y1 = peak.ppm2 - pad2;
      }}
      draw();
    }} else if (peak.minutes != null || peak.rt != null) {{
      const rt = peak.minutes != null ? peak.minutes : peak.rt;
      view.x0 = Math.max(0, rt - 0.6);
      view.x1 = rt + 0.6;
      draw();
    }}
  }}

  function draw() {{
    const dpr = window.devicePixelRatio || 1;
    const rect = canvas.getBoundingClientRect();
    canvas.width = Math.max(1, Math.round(rect.width * dpr));
    canvas.height = Math.max(1, Math.round(rect.height * dpr));
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    const W = rect.width, H = rect.height;
    const s = allSpecs[activeIdx];
    ctx.clearRect(0, 0, W, H);
    if (!s) return;
    const is2D = s.dimension === 2 && s.contours;
    const padL = is2D ? 60 : 48, padR = 16, padT = is2D ? 56 : 16, padB = 34;
    const toX = v => padL + (v - view.x0) / (view.x1 - view.x0 || 1) * (W - padL - padR);
    const toY = v => (H - padB) - (v - view.y0) / (view.y1 - view.y0 || 1) * (H - padT - padB);

    ctx.strokeStyle = "#cbd5e1"; ctx.lineWidth = 1;
    ctx.beginPath(); ctx.moveTo(padL, padT); ctx.lineTo(padL, H - padB); ctx.lineTo(W - padR, H - padB); ctx.stroke();

    ctx.fillStyle = "#64748b"; ctx.font = "11px ui-monospace,Consolas,monospace";
    for (let i = 0; i <= 6; i++) {{
      const xv = view.x0 + (view.x1 - view.x0) * (i / 6);
      const px = toX(xv);
      ctx.fillText(xv.toFixed(s.kind === "LC-MS" ? 1 : 2), px - 14, H - 14);
    }}

    if (s.dimension === 1 && s.x && s.x.length) {{
      if (s.kind === "LC-MS" && s.peaks && s.peaks[activeLcPeak]) {{
        const pk = s.peaks[activeLcPeak];
        const xA = toX(pk.start), xB = toX(pk.end);
        ctx.fillStyle = "#2563eb26";
        ctx.fillRect(Math.min(xA, xB), padT, Math.max(3, Math.abs(xB - xA)), H - padT - padB);
      }}
      for (const a of (s.assignments || [])) {{
        if (lit.cid && a.candidate_id === lit.cid && a.atom_ids.some(id => lit.atoms.has(id)) && a.peak && a.peak.ppm != null) {{
          const pad = (s.isotopes && s.isotopes[0] === "1H") ? 0.04 : 0.6;
          const xA = toX(a.peak.ppm + pad), xB = toX(a.peak.ppm - pad);
          ctx.fillStyle = a.color + "2a";
          ctx.fillRect(Math.min(xA, xB), padT, Math.abs(xB - xA), H - padT - padB);
          ctx.strokeStyle = a.color + "88";
          ctx.strokeRect(Math.min(xA, xB), padT, Math.abs(xB - xA), H - padT - padB);
        }}
      }}
      ctx.strokeStyle = "#0f172a"; ctx.lineWidth = 1.1; ctx.beginPath();
      let started = false;
      for (let i = 0; i < s.x.length; i++) {{
        const px = toX(s.x[i]), py = toY(s.y[i]);
        if (px < padL - 2 || px > W - padR + 2) continue;
        if (!started) {{ ctx.moveTo(px, py); started = true; }} else {{ ctx.lineTo(px, py); }}
      }}
      ctx.stroke();
      for (const a of (s.assignments || [])) {{
        if (a.peak && a.peak.ppm != null) {{
          const px = toX(a.peak.ppm);
          if (px >= padL && px <= W - padR) {{
            ctx.fillStyle = a.color;
            ctx.beginPath(); ctx.arc(px, padT + 10, 4, 0, Math.PI * 2); ctx.fill();
          }}
        }}
      }}
    }} else if (is2D) {{
      // Top 1D margin projection
      if (s.top_trace && s.top_trace.x.length) {{
        const lo = Math.min(view.x0, view.x1), hi = Math.max(view.x0, view.x1);
        let localMax = 0.02;
        for (let i = 0; i < s.top_trace.x.length; i++) {{
          if (s.top_trace.x[i] >= lo && s.top_trace.x[i] <= hi) localMax = Math.max(localMax, s.top_trace.y[i]);
        }}
        ctx.strokeStyle = "#475569"; ctx.lineWidth = 1; ctx.beginPath();
        let st = false;
        for (let i = 0; i < s.top_trace.x.length; i++) {{
          const px = toX(s.top_trace.x[i]);
          if (px < padL || px > W - padR) continue;
          const py = (padT - 4) - (s.top_trace.y[i] / localMax) * (padT - 10);
          if (!st) {{ ctx.moveTo(px, py); st = true; }} else {{ ctx.lineTo(px, py); }}
        }}
        ctx.stroke();
      }}
      // Left 1D margin projection
      if (s.side_trace && s.side_trace.x.length) {{
        const lo = Math.min(view.y0, view.y1), hi = Math.max(view.y0, view.y1);
        let localMax = 0.02;
        for (let i = 0; i < s.side_trace.x.length; i++) {{
          if (s.side_trace.x[i] >= lo && s.side_trace.x[i] <= hi) localMax = Math.max(localMax, s.side_trace.y[i]);
        }}
        ctx.strokeStyle = "#475569"; ctx.lineWidth = 1; ctx.beginPath();
        let st = false;
        for (let i = 0; i < s.side_trace.x.length; i++) {{
          const py = toY(s.side_trace.x[i]);
          if (py < padT || py > H - padB) continue;
          const px = (padL - 4) - (s.side_trace.y[i] / localMax) * (padL - 10);
          if (!st) {{ ctx.moveTo(px, py); st = true; }} else {{ ctx.lineTo(px, py); }}
        }}
        ctx.stroke();
      }}
      const drawLines = (lines, col) => {{
        ctx.strokeStyle = col; ctx.lineWidth = 1;
        for (const poly of lines) {{
          ctx.beginPath();
          poly.forEach((pt, idx) => {{
            const px = toX(pt[0]), py = toY(pt[1]);
            if (idx === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
          }});
          ctx.stroke();
        }}
      }};
      drawLines(s.contours.pos || [], "#2563eb");
      drawLines(s.contours.neg || [], "#dc2626");
      for (const a of (s.assignments || [])) {{
        if (a.peak && a.peak.ppm != null && a.peak.ppm2 != null) {{
          const px = toX(a.peak.ppm), py = toY(a.peak.ppm2);
          const isLit = lit.cid && a.candidate_id === lit.cid && a.atom_ids.some(id => lit.atoms.has(id));
          if (isLit) {{
            ctx.fillStyle = a.color + "38"; ctx.strokeStyle = a.color; ctx.lineWidth = 2;
            ctx.beginPath(); ctx.arc(px, py, 14, 0, Math.PI * 2); ctx.fill(); ctx.stroke();
            ctx.fillStyle = a.color + "28";
            ctx.fillRect(px - 6, 4, 12, padT - 6);
            ctx.fillRect(4, py - 6, padL - 6, 12);
          }}
          ctx.fillStyle = a.color;
          ctx.beginPath(); ctx.arc(px, py, 3.5, 0, Math.PI * 2); ctx.fill();
        }}
      }}
    }}
  }}

  canvas.addEventListener("wheel", e => {{
    e.preventDefault();
    const rect = canvas.getBoundingClientRect();
    const frac = Math.min(1, Math.max(0, (e.clientX - rect.left - 48) / (rect.width - 64)));
    const cx = view.x0 + (view.x1 - view.x0) * frac;
    const f = e.deltaY > 0 ? 1.2 : 0.83;
    view.x0 = cx + (view.x0 - cx) * f;
    view.x1 = cx + (view.x1 - cx) * f;
    draw();
  }}, {{ passive: false }});

  canvas.addEventListener("mousedown", e => {{ drag = {{ x: e.clientX, y: e.clientY, v: {{ ...view }} }}; }});
  window.addEventListener("mouseup", () => {{ drag = null; }});
  canvas.addEventListener("mousemove", e => {{
    const rect = canvas.getBoundingClientRect();
    const s = allSpecs[activeIdx];
    const is2D = s && s.dimension === 2;
    const padL = is2D ? 60 : 48, padR = 16, padT = is2D ? 56 : 16, padB = 34;
    const fx = (e.clientX - rect.left - padL) / (rect.width - padL - padR);
    const xv = view.x0 + (view.x1 - view.x0) * fx;
    readout.textContent = xv.toFixed(2) + (s?.kind === "LC-MS" ? " min" : " ppm");
    if (drag) {{
      const dx = (e.clientX - drag.x) / (rect.width - padL - padR) * (drag.v.x1 - drag.v.x0);
      view.x0 = drag.v.x0 - dx;
      view.x1 = drag.v.x1 - dx;
      draw();
      return;
    }}
    // Reverse hover: spectrum marker -> SVG atom halo
    if (s && s.assignments && s.assignments.length) {{
      const mx = e.clientX - rect.left, my = e.clientY - rect.top;
      const toX = v => padL + (v - view.x0) / (view.x1 - view.x0 || 1) * (rect.width - padL - padR);
      const toY = v => (rect.height - padB) - (v - view.y0) / (view.y1 - view.y0 || 1) * (rect.height - padT - padB);
      let hit = null;
      for (const a of s.assignments) {{
        if (!a.peak || a.peak.ppm == null) continue;
        const ax = toX(a.peak.ppm);
        const ay = is2D && a.peak.ppm2 != null ? toY(a.peak.ppm2) : padT + 10;
        if (Math.hypot(mx - ax, my - ay) <= 12) {{ hit = a; break; }}
      }}
      if (hit) setLit(hit.candidate_id, hit.atom_ids);
      else if (lit.cid) setLit(null, []);
    }}
  }});

  sel.addEventListener("change", () => {{ activeIdx = Number(sel.value); activeLcPeak = 0; resetView(); }});
  document.getElementById("btn-reset").addEventListener("click", resetView);
  window.addEventListener("resize", () => {{ draw(); drawMs(); }});

  // Render structure cards with interactive SVG atom halos
  const cardsEl = document.getElementById("cards");
  document.getElementById("count-label").textContent = (DATA.compounds || []).length + " compounds";
  (DATA.compounds || []).forEach(c => {{
    const card = document.createElement("div");
    card.className = "card";
    card.innerHTML = `<div class="card-head"><span class="dot" style="background:${{c.color}}"></span><span class="cname">${{esc(c.name)}}</span><span class="badge">${{esc(c.word)}}</span></div>`
      + (c.svg ? `<div class="mol-wrap">${{c.svg}}</div>` : "")
      + (c.reason ? `<div class="reason">${{esc(c.reason)}}</div>` : "")
      + `<div class="assigns"></div>`;
    const svgEl = card.querySelector(".mol-wrap svg");
    if (svgEl && c.atoms && c.atoms.length) {{
      const ns = "http://www.w3.org/2000/svg";
      const g = document.createElementNS(ns, "g");
      g.setAttribute("class", "atom-overlay");
      const overlayMap = new Map();
      const byAtom = new Map();
      (c.assignments || []).forEach(a => (a.atom_ids || []).forEach(idx => {{
        if (!byAtom.has(idx)) byAtom.set(idx, []);
        byAtom.get(idx).push(a);
      }}));
      byAtom.forEach((alist, idx) => {{
        const pt = c.atoms[idx];
        if (!pt) return;
        const outer = document.createElementNS(ns, "circle");
        outer.setAttribute("cx", pt[0]); outer.setAttribute("cy", pt[1]); outer.setAttribute("r", "12");
        outer.setAttribute("fill", c.color); outer.setAttribute("opacity", "0");
        const inner = document.createElementNS(ns, "circle");
        inner.setAttribute("cx", pt[0]); inner.setAttribute("cy", pt[1]); inner.setAttribute("r", "7.5");
        inner.setAttribute("fill", "none"); inner.setAttribute("stroke", c.color); inner.setAttribute("stroke-width", "2");
        inner.setAttribute("opacity", "0");
        const hit = document.createElementNS(ns, "circle");
        hit.setAttribute("cx", pt[0]); hit.setAttribute("cy", pt[1]); hit.setAttribute("r", "12");
        hit.setAttribute("fill", "transparent"); hit.style.cursor = "pointer";
        hit.addEventListener("mouseenter", () => setLit(c.id, [idx]));
        hit.addEventListener("mouseleave", () => setLit(null, []));
        hit.addEventListener("click", () => {{
          const cur = allSpecs[activeIdx];
          const match = alist.find(a => cur && a.experiment_id === cur.id) || alist[0];
          if (match) jumpTo(match.experiment_id, match.peak);
        }});
        g.appendChild(outer); g.appendChild(inner); g.appendChild(hit);
        overlayMap.set(idx, {{ outer, inner }});
      }});
      svgEl.appendChild(g);
      atomOverlays.set(c.id, overlayMap);
    }}
    const assignsEl = card.querySelector(".assigns");
    (c.assignments || []).forEach(a => {{
      const btn = document.createElement("button");
      btn.className = "jump";
      btn.textContent = (a.text || (a.peak?.ppm != null ? a.peak.ppm.toFixed(2) + " ppm" : "Signal")) + " ↗";
      btn.addEventListener("mouseenter", () => setLit(c.id, a.atom_ids));
      btn.addEventListener("mouseleave", () => setLit(null, []));
      btn.addEventListener("click", () => jumpTo(a.experiment_id, a.peak));
      assignsEl.appendChild(btn);
    }});
    cardsEl.appendChild(card);
  }});

  // Visual Reaction Scheme & Overview tab
  const ov = document.getElementById("ov-body");
  const sch = DATA.scheme || {{ left: [], right: [], conditions: ["", ""], more: [] }};
  const tileHtml = item => `<div class="scheme-tile">${{item.svg || ""}}<div style="font-weight:600;font-size:12px;">${{esc(item.name)}}</div>`
    + (item.word ? `<div class="badge" style="display:inline-block;margin-top:3px;">${{esc(item.word)}}</div>` : "")
    + (item.ratio ? `<div style="font-size:11px;color:#64748b;margin-top:2px;">${{esc(item.ratio)}}</div>` : "") + `</div>`;
  const schemeHtml = (sch.left.length || sch.right.length) ? `<div class="scheme-row">`
    + sch.left.map(tileHtml).join(`<div style="font-size:18px;color:#64748b;">+</div>`)
    + `<div class="scheme-arrow"><div>${{esc(sch.conditions[0])}}</div><div class="arr">⟶</div><div>${{esc(sch.conditions[1])}}</div></div>`
    + sch.right.map(tileHtml).join("") + `</div>` : "";
  const rowsHtml = sch.right.length ? `<table class="res"><thead><tr><th>Compound</th><th>Result</th><th>Key evidence</th><th>Ratio</th></tr></thead><tbody>`
    + sch.right.map(r => `<tr><td><b>${{esc(r.name)}}</b></td><td><span class="badge">${{esc(r.word)}}</span></td><td>${{esc(r.reason)}}</td><td>${{esc(r.ratio)}}</td></tr>`).join("")
    + `</tbody></table>` : "";
  ov.innerHTML = `<h2>${{esc(DATA.title)}}</h2><p>${{esc(DATA.headline)}}</p>` + schemeHtml + rowsHtml
    + (DATA.notes || []).map(n => `<p style="color:#64748b;font-size:13px;margin-top:10px;">${{esc(n)}}</p>`).join("");

  const tabWork = document.getElementById("tab-work"), tabOv = document.getElementById("tab-ov");
  const workView = document.getElementById("work-view"), ovView = document.getElementById("ov-view");
  tabWork.addEventListener("click", () => {{ tabWork.classList.add("active"); tabOv.classList.remove("active"); workView.style.display = "grid"; ovView.style.display = "none"; draw(); drawMs(); }});
  tabOv.addEventListener("click", () => {{ tabOv.classList.add("active"); tabWork.classList.remove("active"); workView.style.display = "none"; ovView.style.display = "block"; }});

  resetView();
}})();
</script>
</body>
</html>
"""


def export_html(source, out_path: str | Path, progress=None) -> Path:
    """Write a single-file offline interactive HTML viewing copy to ``out_path``. ``progress(sentence, fraction)``
    is told what is being done and how far it is (0 to 1), as ``sharing``'s exports tell it."""
    out = Path(out_path)
    if progress:
        progress("Collecting spectra and structures…", .1)
    payload = build_payload(source)
    if progress:
        progress("Compressing interactive bundle…", .7)
    raw = json.dumps(payload, separators=(",", ":")).encode("utf-8")
    compressed = gzip.compress(raw, compresslevel=6)
    b64 = base64.b64encode(compressed).decode("ascii")
    html = _HTML_TEMPLATE.format(title=escape(payload.get("title") or "Experiment"), payload_b64=b64)
    out.write_text(html, encoding="utf-8")
    if progress:
        progress("Done", 1.)
    return out
