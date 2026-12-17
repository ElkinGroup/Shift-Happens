"""Unit tests for clickable signal jump-links (``signal_links``)."""
from __future__ import annotations

from reactionnmr.ui.workbench import signal_links


def test_encode_and_decode_jump_round_trip():
    href = signal_links.encode_jump("¹H", [6.44], experiment_id="exp-1")
    assert href.startswith("jump:")
    decoded = signal_links.decode_jump(href)
    assert decoded == {"kind": "1H", "pos": [6.44], "exp": "exp-1", "name": None}

    href2d = signal_links.encode_jump("HSQC", [7.10, 129.5])
    assert signal_links.decode_jump(href2d) == {"kind": "HSQC", "pos": [7.1, 129.5], "exp": None, "name": None}

    assert signal_links.decode_jump("compound:c1") is None
    assert signal_links.decode_jump("jump:not-json") is None


def test_linkify_signals_wraps_nmr_and_lcms_mentions_and_leaves_plain_prose_untouched():
    plain, count = signal_links.linkify_signals("No chemical shifts are mentioned here.")
    assert count == 0
    assert plain == "No chemical shifts are mentioned here."

    html, count = signal_links.linkify_signals("Matches 1H 6.44 ppm, HSQC 7.10 / 129.5 ppm, RT 4.12 min and m/z 241.0.")
    assert count == 4
    assert html.count("↗</a>") == 4
    assert "jump:" in html

    jumps = signal_links.extract_jumps("Doublet at 1H 6.44 ppm and 1H 6.44 ppm again, plus m/z 241.0")
    assert len(jumps) == 2
    assert jumps[0][0] == "1H 6.44 ppm"
    assert jumps[1][0] == "m/z 241.0"
