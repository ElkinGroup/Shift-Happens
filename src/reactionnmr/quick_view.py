"""Fast, thread-safe NMR spectrum pictures and un-modeled peak/integration tables for 1-pass Quick analysis and
Copy-Paste consultation.

Nothing is scaled to the tallest signal globally, so an excess
reaction solvent never hides minor side products. Every 1H local maximum above 5x noise is listed, integration regions
are contiguous runs above 10x noise (expressed as % share of total 1H area), each 1H zoom window is scaled to its own
tallest signal (x1 and x25), and 2D maps use per-column t1-ridge-resistant noise.
"""
from __future__ import annotations

import io
import re
from pathlib import Path

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from scipy.ndimage import maximum_filter

WINDOWS_1H = ((0.5, 3.2), (3.2, 5.6), (5.6, 8.6), (8.6, 12.5))
MAX_IMAGES = 16
MAX_1D_PEAKS = 300
MAX_2D_PEAKS = 600


def _mad(values: np.ndarray) -> float:
    if values.size == 0:
        return 1.0
    med = float(np.median(values))
    return 1.4826 * float(np.median(np.abs(values - med)))


def _noise_1d(y: np.ndarray) -> float:
    """Robust spread of a signal-free region: 10th percentile of window MAD over 4% windows."""
    if y.size < 16:
        return _mad(y) or 1.0
    n = max(64, len(y) // 25)
    if n >= len(y):
        return _mad(y) or 1.0
    step = max(1, n // 2)
    mads = [_mad(y[i:i + n]) for i in range(0, len(y) - n + 1, step)]
    return float(np.percentile(mads, 10)) if mads else (_mad(y) or 1.0)


def _runs_above(x: np.ndarray, y: np.ndarray, level: float, pad: float) -> list[tuple[float, float]]:
    hot = y > level
    edges = np.flatnonzero(np.diff(np.concatenate(([0], hot.astype(int), [0]))))
    out: list[tuple[float, float]] = []
    for start, stop in zip(edges[::2], edges[1::2]):
        low, high = float(x[start]) - pad, float(x[stop - 1]) + pad
        if out and low <= out[-1][1]:
            out[-1] = (out[-1][0], max(out[-1][1], high))
        else:
            out.append((low, high))
    return out


def _render_png(fig: Figure) -> bytes:
    from . import consult_tools

    FigureCanvasAgg(fig)
    fig.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png")
    fig.clear()
    return consult_tools.fit_picture(buf.getvalue())


def _safe_tag(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", str(text or "NMR")).strip("_") or "NMR"


def _one_d(x: np.ndarray, y: np.ndarray, label: str, kind: str, header_extra: str,
           text: list[str], images: list[dict], remaining_images: int) -> int:
    order = np.argsort(x)
    x = x[order].astype(float, copy=False)
    y = y[order].astype(float, copy=False)
    y = y - float(np.median(y))
    sigma = _noise_1d(y) or 1.0
    tops = [i for i in range(1, len(y) - 1) if y[i] > y[i - 1] and y[i] >= y[i + 1] and y[i] > 5.0 * sigma]
    if len(tops) > MAX_1D_PEAKS:
        tops = sorted(tops, key=lambda i: -y[i])[:MAX_1D_PEAKS]

    text.append(f"=== {label}: {kind}, one-dimensional{header_extra}. Noise = 1. ===")
    if kind.upper() == "1H" and len(x) >= 2:
        step = abs(float(x[1] - x[0]))
        found = _runs_above(x, y, 10.0 * sigma, 0.02)
        areas = [float(np.sum(y[(x >= lo) & (x <= hi)]) * step) for lo, hi in found]
        total = sum(a for a in areas if a > 0) or 1.0
        text.append("Integration regions (ppm from, to, centre, share of total area in %):")
        for (lo, hi), area in sorted(zip(found, areas), reverse=True):
            if area > 0:
                text.append(f"{hi:.3f}  {lo:.3f}  {(lo + hi) / 2:.3f}  {100.0 * area / total:.4f}")
        text.append("")
    text.append("Maxima over 5x noise (ppm, height over noise):")
    for i in sorted(tops, key=lambda idx: -x[idx]):
        text.append(f"{x[i]:.4f}  {y[i] / sigma:.0f}")
    text.append("")

    if remaining_images <= 0:
        return 0

    spans: list[tuple[float, float, int]] = [(float(x.min()), float(x.max()), 1)]
    if kind.upper() == "1H":
        spans += [(lo, hi, z) for lo, hi in WINDOWS_1H for z in (1, 25)]

    made = 0
    for lo, hi, zoom in spans:
        if made >= remaining_images:
            break
        keep = (x >= lo) & (x <= hi)
        if int(keep.sum()) < 10:
            continue
        top = float(y[keep].max()) or 1.0
        fig = Figure(figsize=(14, 5), dpi=110)
        ax = fig.add_subplot(111)
        ax.plot(x[keep], y[keep], lw=0.7, color="black")
        ax.set_xlim(hi, lo)
        ax.set_ylim(-0.03 * top / zoom, top / zoom)
        ax.set_xlabel(f"{kind} shift (ppm)")
        ax.set_title(f"{label} ({kind}): {lo:.1f} to {hi:.1f} ppm, vertical scale x{zoom} of this window's tallest signal")
        ax.minorticks_on()
        ax.grid(True, which="both", lw=0.3, alpha=0.5)
        fname = f"{len(images) + 1:02d}_{_safe_tag(label)}_{_safe_tag(kind)}_{lo:.1f}_to_{hi:.1f}_x{zoom}.png"
        images.append({"name": fname, "bytes": _render_png(fig)})
        made += 1
    return made


def _two_d(arr: np.ndarray, ax0: np.ndarray, ax1: np.ndarray, label: str, kind: str,
           isotopes: list[str], header_extra: str, text: list[str], images: list[dict],
           remaining_images: int) -> int:
    arr = np.asarray(arr, dtype=float)
    if arr.ndim != 2 or arr.size == 0:
        return 0
    floor = _mad(arr.ravel())
    if not floor:
        # More than half the points are equal (a sparse non-uniform-sampling reconstruction is mostly exact zeros):
        # the spread of all points is 0, so the noise is read from the points that hold a value.
        filled = np.abs(arr[arr != 0])
        floor = 1.4826 * float(np.median(filled)) if filled.size else 1.0
    # Per-position noise along indirect axis prevents t1-noise streaks of tall signals from flooding maxima.
    center = np.median(arr, axis=1, keepdims=True)
    sigma = np.maximum(1.4826 * np.median(np.abs(arr - center), axis=1, keepdims=True), floor)
    size = np.abs(arr)
    level = 8.0
    rows = cols = np.array([], dtype=int)
    while True:
        peak = (size == maximum_filter(size, size=(5, 5))) & (size > level * sigma)
        rows, cols = np.nonzero(peak)
        if len(rows) <= MAX_2D_PEAKS or level > 1e6:
            break
        level *= 1.5

    iso0 = isotopes[0] if len(isotopes) > 0 and isotopes[0] else "axis 1"
    iso1 = isotopes[1] if len(isotopes) > 1 and isotopes[1] else "axis 2"
    listed = "Local maxima"
    if len(rows) > MAX_2D_PEAKS:
        tallest = np.argsort(-(size[rows, cols] / sigma[rows, 0]), kind="stable")[:MAX_2D_PEAKS]
        listed = f"The {MAX_2D_PEAKS} tallest of {len(rows)} local maxima"
        rows, cols = rows[tallest], cols[tallest]
    text.append(f"=== {label}: {kind}, two-dimensional; axes {iso0} and {iso1}{header_extra}. Noise = 1. ===")
    text.append(f"{listed} over {level:.0f}x noise ({iso0} ppm, {iso1} ppm, sign, height over noise), sorted by {iso0}:")
    for r, c in sorted(zip(rows, cols), key=lambda rc: -float(ax0[rc[0]])):
        sign = "+" if arr[r, c] > 0 else "-"
        text.append(f"{float(ax0[r]):.3f}  {float(ax1[c]):.2f}  {sign}  {float(size[r, c] / sigma[r, 0]):.0f}")
    text.append("")

    if remaining_images <= 0:
        return 0

    levels = [8.0 * floor * (2.0 ** k) for k in range(9)]
    fig = Figure(figsize=(11, 8), dpi=110)
    ax = fig.add_subplot(111)
    try:
        ax.contour(ax0, ax1, arr.T, levels=levels, colors="tab:red", linewidths=0.5)
    except Exception:
        pass
    try:
        ax.contour(ax0, ax1, -arr.T, levels=levels, colors="tab:blue", linewidths=0.5)
    except Exception:
        pass
    ax.set_xlim(float(np.max(ax0)), float(np.min(ax0)))
    ax.set_ylim(float(np.max(ax1)), float(np.min(ax1)))
    ax.set_xlabel(f"{iso0} shift (ppm)")
    ax.set_ylabel(f"{iso1} shift (ppm)")
    ax.set_title(f"{label} ({kind}): red positive, blue negative; lowest contour 8x noise, each level x2")
    ax.grid(True, lw=0.3, alpha=0.5)
    fname = f"{len(images) + 1:02d}_{_safe_tag(label)}_{_safe_tag(kind)}.png"
    images.append({"name": fname, "bytes": _render_png(fig)})
    return 1


def _ordered_spectra(store, data: dict | None) -> list[dict]:
    """Return unique target NMR spectra from the packet (or store), analyzed timepoint first."""
    from .assignments import analyzed

    own_sample, _ = analyzed(store)
    spectra = list((data or {}).get("spectra") or [])
    if not spectra:
        for idx, exp in enumerate(store.list("experiment"), 1):
            if exp.get("role") != "target" or not exp.get("dimension"):
                continue
            spectra.append({
                "label": f"S{idx}",
                "experiment_id": exp["id"],
                "kind": str(exp.get("kind") or exp.get("experiment_type") or "NMR"),
                "isotopes": [a.get("isotope") or "" for a in (exp.get("axes") or [])],
                "timepoint": "",
                "solvent": exp.get("solvent") or "",
            })

    exps_by_id = {e["id"]: e for e in store.list("experiment")}
    seen_hashes: set[str] = set()
    ordered: list[tuple[int, int, dict, dict]] = []
    for pos, spec in enumerate(spectra):
        exp = exps_by_id.get(spec.get("experiment_id"))
        if not exp or not exp.get("data_hash") or not exp.get("axes"):
            continue
        dh = str(exp["data_hash"])
        if dh in seen_hashes:
            continue
        seen_hashes.add(dh)
        is_own = 0 if (own_sample and exp.get("sample_id") == own_sample) else 1
        kind_u = str(spec.get("kind") or exp.get("kind") or "").upper()
        kind_rank = 0 if kind_u == "1H" else 1 if exp.get("dimension") == 1 else 2
        ordered.append((is_own, kind_rank * 100 + pos, spec, exp))
    ordered.sort(key=lambda item: (item[0], item[1]))
    return [{"spec": spec, "exp": exp} for _, _, spec, exp in ordered]


def build_quick_view(store, data: dict | None = None, picture_dir: Path | None = None,
                     max_images: int = MAX_IMAGES) -> dict:
    """Render thread-safe NMR spectrum PNGs and raw peak/integration tables directly from ``store``.

    When ``picture_dir`` is provided, the exact PNG bytes are also written into ``picture_dir`` (clearing stale PNGs)
    so Copy-Paste attaches the exact same pictures that API Quick sends.
    """
    from .assignments import _offsets
    from .processed_spectra import effective_experiment

    items = _ordered_spectra(store, data)
    text: list[str] = []
    images: list[dict] = []

    for entry in items:
        spec, exp = entry["spec"], entry["exp"]
        try:
            eff = effective_experiment(store, exp)
        except Exception:
            eff = exp
        try:
            arr = np.asarray(store.read_array(eff["data_hash"]), dtype=float)
            axes = [np.asarray(store.read_array(a["values_hash"]), dtype=float) for a in (eff.get("axes") or [])]
        except Exception:
            continue
        if not axes or arr.size == 0:
            continue
        offsets = _offsets(store, eff)
        axes = [ax + (float(offsets[i]) if i < len(offsets) else 0.0) for i, ax in enumerate(axes)]
        label = spec.get("label") or eff.get("name") or "NMR"
        kind = str(spec.get("kind") or eff.get("kind") or eff.get("experiment_type") or "NMR")
        tp = spec.get("timepoint") or ""
        solv = spec.get("solvent") or eff.get("solvent") or ""
        extra_bits = [bit for bit in (tp, solv) if bit]
        header_extra = f" ({', '.join(extra_bits)})" if extra_bits else ""
        rem = max(0, max_images - len(images))
        if arr.ndim == 1:
            _one_d(axes[0], arr, label, kind, header_extra, text, images, rem)
        elif arr.ndim == 2 and len(axes) >= 2:
            isotopes = [a.get("isotope") or "" for a in (eff.get("axes") or [])]
            # Store keeps 2D maps as [indirect (ax1), direct (ax0)].
            mat = arr.T if arr.shape == (len(axes[1]), len(axes[0])) else arr
            if mat.shape == (len(axes[0]), len(axes[1])):
                _two_d(mat, axes[0], axes[1], label, kind, isotopes, header_extra, text, images, rem)

    if picture_dir is not None:
        pdir = Path(picture_dir)
        pdir.mkdir(parents=True, exist_ok=True)
        for old in pdir.glob("*.png"):
            try:
                old.unlink()
            except OSError:
                pass
        for img in images:
            out_path = pdir / img["name"]
            out_path.write_bytes(img["bytes"])
            img["path"] = str(out_path)

    return {"peaks_text": "\n".join(text).strip(), "images": images}
