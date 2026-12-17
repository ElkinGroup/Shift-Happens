"""Clickable signal jump-links (``jump:...``) for navigating from prose, tables and cards directly to a spectrum peak.

``encode_jump`` / ``decode_jump`` serialize a target signal into a ``QLabel`` / ``QTextBrowser`` anchor URL.
``linkify_signals`` turns inline chemical shifts (``1H 6.44 ppm``, ``HSQC 7.10 / 129.5 ppm``) and LC-MS references
(``RT 4.12 min``, ``m/z 241.0``) into ``↗`` anchor links without altering prose that has no signal mentions.
``resolve_experiment`` maps a jump payload to an experiment id and peak dict in the active ``Session``.
"""
from __future__ import annotations

import json
import re
from html import escape
from urllib.parse import quote, unquote

NUCLEUS_MAP = {
    "¹H": "1H", "1H": "1H", "1h": "1H",
    "¹³C": "13C", "13C": "13C", "13c": "13C",
    "¹⁹F": "19F", "19F": "19F", "19f": "19F",
    "³¹P": "31P", "31P": "31P", "31p": "31P",
}

DEFAULT_LINK_STYLE = "color:#2563eb; text-decoration:none; font-weight:500;"

_SIGNAL_RE = re.compile(
    r"(?P<two_d>\b(?:HSQC|HMBC|COSY|NOESY|ROESY|TOCSY)\b\s+(?P<p1>-?\d+(?:\.\d+)?)\s*[/×]\s*(?P<p2>-?\d+(?:\.\d+)?)(?:\s*ppm)?)"
    r"|(?P<nuc_shift>(?:¹H|1H|¹³C|13C|¹⁹F|19F|³¹P|31P)\s+(?:δ\s*)?(?P<np>-?\d+\.\d+)(?:\s*ppm)?)"
    r"|(?P<bare_ppm>(?:δ\s*)?(?P<bp>-?\d+\.\d+)\s*ppm\b)"
    r"|(?P<rt>\b(?:RT|rt|tR)\s*=?\s*(?P<rtv>\d+(?:\.\d+)?)\s*min\b)"
    r"|(?P<mz>\bm/z\s*=?\s*(?P<mzv>\d+(?:\.\d+)?))",
)


def normalize_kind(kind: str) -> str:
    text = (kind or "").strip()
    if text in NUCLEUS_MAP:
        return NUCLEUS_MAP[text]
    upper = text.upper().replace("–", "-")
    if upper in ("LC-MS", "LCMS", "UV", "TIC", "EIC", "RT", "M/Z"):
        return "LC-MS" if upper in ("LC-MS", "LCMS", "UV", "TIC", "EIC") else upper
    return upper or "1H"


def encode_jump(kind: str, position: list[float] | tuple[float, ...],
                experiment_id: str | None = None, name: str | None = None) -> str:
    payload: dict = {"kind": normalize_kind(kind), "pos": [round(float(v), 4) for v in position]}
    if experiment_id:
        payload["exp"] = experiment_id
    if name:
        payload["name"] = name
    return "jump:" + quote(json.dumps(payload, separators=(",", ":")), safe="")


def decode_jump(url: str) -> dict | None:
    if not isinstance(url, str) or not url.startswith("jump:"):
        return None
    try:
        data = json.loads(unquote(url[5:]))
        if not isinstance(data, dict) or not isinstance(data.get("pos"), list) or not data["pos"]:
            return None
        return {
            "kind": normalize_kind(str(data.get("kind") or "1H")),
            "pos": [float(v) for v in data["pos"]],
            "exp": data.get("exp"),
            "name": data.get("name"),
        }
    except (ValueError, TypeError):
        return None


def resolve_experiment(session, kind: str, position: list[float],
                       timepoint_id: str | None = None,
                       experiment_id: str | None = None) -> tuple[str | None, dict]:
    """Return ``(experiment_id, peak_dict)`` for a jump target in ``session``."""
    norm = normalize_kind(kind)
    tp = timepoint_id or session.selected_timepoint()
    experiments = session.experiments(tp) if tp else []

    chosen = None
    if experiment_id:
        chosen = next((exp for exp in experiments if exp["id"] == experiment_id), None)
        if chosen is None:
            for other_tp in session.timepoints():
                found = next((exp for exp in session.experiments(other_tp["id"]) if exp["id"] == experiment_id), None)
                if found is not None:
                    chosen = found
                    break

    if chosen is None:
        if norm in ("LC-MS", "RT", "M/Z"):
            chosen = next((exp for exp in experiments if exp.get("kind") == "LC-MS"), None)
        elif norm in ("1H", "13C", "19F", "31P"):
            chosen = next(
                (exp for exp in experiments if exp.get("dimension") == 1
                 and (norm in (exp.get("isotopes") or ()) or normalize_kind(exp.get("kind") or "") == norm)),
                None,
            )
        else:
            chosen = next(
                (exp for exp in experiments if exp.get("dimension") == 2
                 and norm in (exp.get("kind") or "").upper()),
                None,
            )
            if chosen is None and len(position) >= 2:
                chosen = next((exp for exp in experiments if exp.get("dimension") == 2), None)

    if chosen is None:
        return None, {}

    if chosen.get("kind") == "LC-MS" or norm in ("LC-MS", "RT", "M/Z"):
        if norm == "M/Z":
            return chosen["id"], {"mz": float(position[0]), "zoom": True}
        peak = {"minutes": float(position[0]), "rt": float(position[0]), "zoom": True}
        if len(position) >= 2:
            peak["mz"] = float(position[1])
        return chosen["id"], peak

    if chosen.get("dimension") == 2 and len(position) >= 2:
        return chosen["id"], {"ppm": float(position[0]), "ppm2": float(position[1])}
    return chosen["id"], {"ppm": float(position[0]), "ppm2": None}


def _match_to_jump(match: re.Match) -> tuple[str, list[float]]:
    if match.group("two_d"):
        kind = match.group("two_d").split()[0].upper()
        return kind, [float(match.group("p1")), float(match.group("p2"))]
    if match.group("nuc_shift"):
        raw_nuc = match.group("nuc_shift").split()[0]
        return normalize_kind(raw_nuc), [float(match.group("np"))]
    if match.group("bare_ppm"):
        val = float(match.group("bp"))
        return ("1H" if -5. <= val <= 20. else "13C"), [val]
    if match.group("rt"):
        return "RT", [float(match.group("rtv"))]
    return "M/Z", [float(match.group("mzv"))]


def linkify_signals(text: str, *, escape_html: bool = True, style: str = DEFAULT_LINK_STYLE) -> tuple[str, int]:
    """Wrap inline shift / cross-peak / LC-MS mentions in ``<a href="jump:...">... ↗</a>``.

    Returns ``(html, link_count)``. When ``link_count == 0``, callers that want to preserve plain text can keep the
    original string untouched.
    """
    if not text:
        return "", 0
    parts: list[str] = []
    last = 0
    count = 0
    style_attr = f' style="{style}"' if style else ""
    for match in _SIGNAL_RE.finditer(text):
        before = text[last:match.start()]
        parts.append(escape(before) if escape_html else before)
        kind, pos = _match_to_jump(match)
        href = encode_jump(kind, pos)
        label = escape(match.group(0)) if escape_html else match.group(0)
        parts.append(f'<a href="{href}"{style_attr}>{label}\u202f↗</a>')
        last = match.end()
        count += 1
    tail = text[last:]
    parts.append(escape(tail) if escape_html else tail)
    return "".join(parts), count


def extract_jumps(text: str) -> list[tuple[str, str]]:
    """Return deduplicated ``(label, href)`` pairs for every signal mentioned in ``text``."""
    seen: set[tuple[str, tuple[float, ...]]] = set()
    out: list[tuple[str, str]] = []
    for match in _SIGNAL_RE.finditer(text or ""):
        kind, pos = _match_to_jump(match)
        key = (kind, tuple(round(v, 3) for v in pos))
        if key in seen:
            continue
        seen.add(key)
        out.append((match.group(0), encode_jump(kind, pos)))
    return out


# ---- Hover mini-spectrum preview popup --------------------------------------------------------------------------

_PREVIEW_POPUP = None


def render_signal_preview(session, experiment_id: str, peak: dict, *, color: str = "#2563eb",
                          width: int = 220, height: int = 96, dpr: float = 2.0):
    """Render a crisp miniature 1D/2D/LC-MS spectrum cutout for ``(experiment_id, peak)`` as ``(QPixmap, caption)``.

    Returns ``(None, "")`` if the spectrum cannot be read.
    """
    import numpy as np
    from PySide6.QtCore import Qt
    from PySide6.QtGui import QPixmap

    try:
        spec = session.spectrum(experiment_id)
    except Exception:
        return None, ""
    if not spec:
        return None, ""

    # LC-MS chromatogram snippet
    if spec.get("kind") == "LC-MS":
        from ... import lc_table
        key = lc_table.default_key(spec)
        if not key:
            return None, ""
        time_arr, sig_arr, _ = lc_table.trace_of(spec, key)
        if not len(time_arr):
            return None, ""
        rt = peak.get("minutes") if peak.get("minutes") is not None else peak.get("rt")
        if rt is None and peak.get("mz") is not None:
            rt = lc_table.time_of_mass(spec, float(peak["mz"]))
        if rt is None:
            return None, ""
        rt = float(rt)
        lo, hi = rt - 0.6, rt + 0.6
        mask = (time_arr >= lo) & (time_arr <= hi)
        if not mask.any():
            return None, ""
        tx, ty = np.asarray(time_arr[mask], dtype=float), np.asarray(sig_arr[mask], dtype=float)
        pix = _paint_1d_snippet(tx, ty, rt, [rt - 0.08, rt + 0.08], color, width, height, dpr, invert_x=False, unit="min")
        return pix, f"LC-MS · {rt:.2f} min"

    axes = spec.get("axes") or []
    data = spec.get("data")
    exp = spec.get("experiment") or {}
    isotopes = exp.get("isotopes") or ["1H"]

    # 2D NMR snippet via report_document.region_png
    if len(axes) >= 2 and peak.get("ppm") is not None and peak.get("ppm2") is not None:
        from . import report_document
        png = report_document.region_png(spec, {
            "experiment_id": experiment_id,
            "kind": exp.get("kind") or "2D",
            "predicted": None,
            "peak": [float(peak["ppm"]), float(peak["ppm2"])],
            "state": "seen",
        })
        if png:
            pix = QPixmap()
            if pix.loadFromData(png, "PNG"):
                return pix.scaled(int(width * dpr), int(height * dpr), Qt.AspectRatioMode.KeepAspectRatio,
                                  Qt.TransformationMode.SmoothTransformation), f"{exp.get('kind', '2D')} · {float(peak['ppm']):.2f} / {float(peak['ppm2']):.1f} ppm"
        return None, ""

    # 1D NMR snippet
    if len(axes) >= 1 and data is not None and peak.get("ppm") is not None:
        x_arr = np.asarray(axes[0], dtype=float)
        y_arr = np.asarray(data, dtype=float)
        ppm = float(peak["ppm"])
        is_h = isotopes[0] == "1H"
        span = peak.get("range")
        if span and len(span) == 2:
            rlo, rhi = sorted(float(v) for v in span)
            half = max((rhi - rlo) * 1.4, 0.25 if is_h else 3.0)
            center = (rlo + rhi) / 2.0
            band = [rlo, rhi]
        else:
            half = 0.35 if is_h else 4.0
            center = ppm
            pad = 0.035 if is_h else 0.6
            band = [ppm - pad, ppm + pad]
        mask = (x_arr >= center - half) & (x_arr <= center + half)
        if not mask.any():
            return None, ""
        sx, sy = x_arr[mask], y_arr[mask]
        pix = _paint_1d_snippet(sx, sy, ppm, band, color, width, height, dpr, invert_x=True, unit="ppm")
        nuc = {"1H": "¹H", "13C": "¹³C", "19F": "¹⁹F", "31P": "³¹P"}.get(isotopes[0], isotopes[0])
        return pix, f"{nuc} · {ppm:.2f} ppm"

    return None, ""


def _paint_1d_snippet(x, y, center, band, color, width, height, dpr, *, invert_x=True, unit="ppm"):
    import numpy as np
    from PySide6.QtCore import QPointF, QRectF, Qt
    from PySide6.QtGui import QColor, QFont, QPainter, QPainterPath, QPen, QPixmap

    pix = QPixmap(int(width * dpr), int(height * dpr))
    pix.setDevicePixelRatio(dpr)
    pix.fill(QColor("#ffffff"))
    painter = QPainter(pix)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)

    pad_l, pad_r, pad_t, pad_b = 8.0, 8.0, 8.0, 18.0
    pw, ph = width - pad_l - pad_r, height - pad_t - pad_b
    xmin, xmax = float(np.min(x)), float(np.max(x))
    ymin = min(0.0, float(np.min(y)))
    ymax = float(np.max(y))
    if ymax <= ymin:
        ymax = ymin + 1.0

    def to_x(v):
        frac = (xmax - v) / (xmax - xmin or 1.0) if invert_x else (v - xmin) / (xmax - xmin or 1.0)
        return pad_l + frac * pw

    def to_y(v):
        return pad_t + ph - (v - ymin) / (ymax - ymin) * ph

    # Translucent highlight band
    bx0, bx1 = sorted((to_x(band[0]), to_x(band[1])))
    tint = QColor(color)
    fill = QColor(tint)
    fill.setAlpha(42)
    painter.fillRect(QRectF(bx0, pad_t, max(3.0, bx1 - bx0), ph), fill)

    # Spectrum curve (downsample to ~300 pts for crisp preview)
    step = max(1, len(x) // 300)
    xs, ys = x[::step], y[::step]
    path = QPainterPath()
    for i, (xv, yv) in enumerate(zip(xs, ys)):
        pt = QPointF(to_x(float(xv)), to_y(float(yv)))
        if i == 0:
            path.moveTo(pt)
        else:
            path.lineTo(pt)
    painter.setPen(QPen(QColor("#0f172a"), 1.1))
    painter.drawPath(path)

    # Bottom axis & ticks
    painter.setPen(QPen(QColor("#cbd5e1"), 1.0))
    painter.drawLine(QPointF(pad_l, pad_t + ph), QPointF(width - pad_r, pad_t + ph))
    font = QFont("Arial", 7)
    painter.setFont(font)
    painter.setPen(QColor("#64748b"))
    left_val, right_val = (xmax, xmin) if invert_x else (xmin, xmax)
    painter.drawText(QRectF(pad_l, pad_t + ph + 1, 60, 14), Qt.AlignmentFlag.AlignLeft, f"{left_val:.2f}")
    painter.drawText(QRectF(width / 2 - 30, pad_t + ph + 1, 60, 14), Qt.AlignmentFlag.AlignHCenter, f"{center:.2f} {unit}")
    painter.drawText(QRectF(width - pad_r - 60, pad_t + ph + 1, 60, 14), Qt.AlignmentFlag.AlignRight, f"{right_val:.2f}")
    painter.end()
    return pix


class SignalPreviewPopup:
    """Lightweight floating mini-spectrum preview card shown when hovering a ``↗`` signal jump-link."""

    def __init__(self):
        from PySide6.QtCore import Qt
        from PySide6.QtWidgets import QFrame, QLabel, QVBoxLayout

        self.frame = QFrame(None, Qt.WindowType.ToolTip | Qt.WindowType.FramelessWindowHint)
        self.frame.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating, True)
        self.frame.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        self.frame.setStyleSheet(
            "QFrame { background: #ffffff; border: 1px solid #cbd5e1; border-radius: 8px; }"
        )
        layout = QVBoxLayout(self.frame)
        layout.setContentsMargins(6, 5, 6, 5)
        layout.setSpacing(3)
        self.title = QLabel()
        self.title.setStyleSheet("QLabel { color: #334155; font-size: 10px; font-weight: 600; border: none; }")
        self.image = QLabel()
        self.image.setStyleSheet("QLabel { border: none; }")
        layout.addWidget(self.title)
        layout.addWidget(self.image)

    def show_preview(self, pixmap, caption: str):
        from PySide6.QtGui import QCursor

        if pixmap is None or pixmap.isNull():
            self.hide()
            return
        self.title.setText(caption)
        self.image.setPixmap(pixmap)
        self.frame.adjustSize()
        pos = QCursor.pos()
        self.frame.move(pos.x() + 14, pos.y() + 16)
        self.frame.show()

    def hide(self):
        self.frame.hide()


def _popup() -> SignalPreviewPopup:
    global _PREVIEW_POPUP
    if _PREVIEW_POPUP is None:
        _PREVIEW_POPUP = SignalPreviewPopup()
    return _PREVIEW_POPUP


def install_preview(label, session, color: str = "#2563eb"):
    """Attach a hover mini-spectrum preview popup to any ``QLabel`` containing ``jump:...`` links."""
    def _on_hover(link: str):
        if not link or not link.startswith("jump:"):
            _popup().hide()
            return
        data = decode_jump(link)
        if not data:
            _popup().hide()
            return
        exp_id, peak = resolve_experiment(session, data["kind"], data["pos"], experiment_id=data.get("exp"))
        if not exp_id:
            _popup().hide()
            return
        pix, cap = render_signal_preview(session, exp_id, peak, color=color)
        _popup().show_preview(pix, cap)

    label.linkHovered.connect(_on_hover)
    label.linkActivated.connect(lambda _link: _popup().hide())


def install_widget_preview(widget, session, get_target, color: str = "#2563eb"):
    """Attach a hover mini-spectrum preview popup to a widget (e.g., ``AssignmentRow.jump_link``)."""
    from PySide6.QtCore import QEvent, QObject

    class _Filter(QObject):
        def eventFilter(self, obj, event):
            t = event.type()
            if t == QEvent.Type.Enter:
                target = get_target()
                if target:
                    exp_id, peak = target
                    pix, cap = render_signal_preview(session, exp_id, peak, color=color)
                    _popup().show_preview(pix, cap)
            elif t in (QEvent.Type.Leave, QEvent.Type.MouseButtonPress, QEvent.Type.Hide):
                _popup().hide()
            return False

    flt = _Filter(widget)
    widget.installEventFilter(flt)
    widget._signal_preview_filter = flt

