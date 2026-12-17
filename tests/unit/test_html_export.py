"""Unit tests for single-file offline interactive HTML export (``html_export``)."""
from __future__ import annotations

import base64
import gzip
import json
import re

from reactionnmr import html_export
from reactionnmr.example import example_path


def test_export_html_writes_self_contained_offline_bundle_with_scrubbed_payload(tmp_path):
    folder = example_path(tmp_path / "example")
    out = tmp_path / "viewing_copy.html"
    result = html_export.export_html(folder, out)
    assert result == out
    text = out.read_text(encoding="utf-8")

    # Self-contained: zero external CDN/HTTP script or stylesheet tags (ignore standard SVG XML namespace)
    assert "<!DOCTYPE html>" in text
    assert "DecompressionStream" in text
    assert "https://" not in text
    assert "http://" not in text.replace("http://www.w3.org/2000/svg", "")

    # Local path scrubbed from payload
    assert str(tmp_path) not in text

    # Round-trip gzip + base64 payload verification
    match = re.search(r'<script id="sh-payload" type="application/octet-stream">([^<]+)</script>', text)
    assert match is not None
    payload = json.loads(gzip.decompress(base64.b64decode(match.group(1).strip())).decode("utf-8"))
    assert payload["version"] == 2
    assert payload["compounds"]
    assert any(c["svg"].startswith("<?xml") or "<svg" in c["svg"] for c in payload["compounds"])
    assert any(c["atoms"] for c in payload["compounds"])
    assert payload["scheme"]["left"] and payload["scheme"]["right"]
    assert any("<svg" in item["svg"] for item in payload["scheme"]["right"])
    assert payload["spectra"]
    assert payload["spectra"][0]["dimension"] == 1
    assert len(payload["spectra"][0]["x"]) > 100
    assert "atom-overlay" in text
    assert "ms-plot" in text
