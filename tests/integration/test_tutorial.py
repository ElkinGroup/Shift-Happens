"""End-to-end verification of the showcase Full analysis example, GuidedTour, and idiot-proof API key helpers."""
import os
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import threading

import pytest
from PySide6.QtWidgets import QApplication

from reactionnmr import ai_services, detailed, example
from reactionnmr.store import Store
from reactionnmr.ui.theme import apply_theme
from reactionnmr.ui.workbench import detailed_view, release, tutorial, window as frame
from reactionnmr.ui.workbench.session import Session


@pytest.fixture(scope="module")
def app():
    application = QApplication.instance() or QApplication([])
    apply_theme(application)
    return application


def test_showcase_example_has_saved_full_analysis_and_opens_without_api_key(app, tmp_path, no_stored_credentials):
    path = example.example_path(tmp_path, name="mitsunobu")
    assert path.name.startswith("Mitsunobu example")
    with Store(path) as store:
        record = detailed.latest(store)
        assert record is not None and record.get("status") == "finished"
    session = Session(path)
    try:
        dialog = detailed_view.DetailedDialog(session)
        assert dialog.pages.currentIndex() == 2
        assert "N-tosyl" in dialog.report.toPlainText()
        dialog.close()
    finally:
        session.close()


def test_guided_tour_walks_all_steps_and_opens_showcase(app, isolated_settings, no_stored_credentials, monkeypatch):
    monkeypatch.setattr(frame, "system_animations_off", lambda: True)
    win = frame.Workbench()
    win.resize(1440, 900)
    win.show()
    app.processEvents()
    try:
        win.start_tour()
        assert win.tour.isVisible() and win.tour.index == 0
        assert frame.clipped_text(win.tour) == []
        win.tour.next_step()   # Step 2: opens showcase example
        app.processEvents()
        assert win.tour.index == 1 and win.bench is not None
        assert win.bench.detailed.isEnabled()   # enabled without API key because showcase has a saved report
        win.tour.next_step()   # Step 3: compound <-> peak
        win.tour.next_step()   # Step 4: Overview
        win.tour.next_step()   # Step 5: Full analysis & Print report
        assert win.tour.index == 4 and win.tour.next_button.text() == "Done"
        win.tour.next_step()   # Finishes tour
        assert not win.tour.isVisible()
    finally:
        win.close()
        app.processEvents()


def test_tutorial_auto_opens_once_on_0_3_16_has_skip_and_reopens_from_corner_question_mark(
    app, isolated_settings, no_stored_credentials, monkeypatch
):
    monkeypatch.setattr(frame, "system_animations_off", lambda: True)
    # Simulate an existing 0.3.15 user who already saw the old fresh-install welcome.
    release._settings().setValue(release.WELCOMED, True)
    assert not tutorial.tour_seen()
    win = frame.Workbench()
    win.resize(1440, 900)
    win.show()
    app.processEvents()
    try:
        # First open of 0.3.16 auto-starts the tutorial once.
        shown = win.greet_on_start(False)
        app.processEvents()
        assert shown is win.tour and win.tour.isVisible() and win.tour.index == 0
        assert tutorial.tour_seen()
        assert win.tour.skip_button.isVisible() and "Skip" in win.tour.skip_button.text()
        assert frame.clipped_text(win.tour) == []
        # Clicking Skip hides the tutorial immediately without opening any experiment.
        win.tour.skip_button.click()
        app.processEvents()
        assert not win.tour.isVisible() and win.session is None
        # Second launch of 0.3.16 does not auto-open the tutorial again.
        assert win.greet_on_start(False) is None
        assert not win.tour.isVisible()
        # The "?" button in the corner of the start screen reopens the tutorial anytime.
        assert win.start.tour_button.text() == "?" and win.start.tour_button.isVisible()
        assert win.start.rect().contains(win.start.tour_button.geometry())
        win.start.tour_button.click()
        app.processEvents()
        assert win.tour.isVisible() and win.tour.index == 0
        # No clipped text on the tutorial or "?" button at narrow window size either.
        win.resize(960, 600)
        app.processEvents()
        assert frame.clipped_text(win.tour) == []
        assert win.start.rect().contains(win.start.tour_button.geometry())
        assert not any(words == "?" for _cls, words, _why in frame.clipped_text(win.start))
        win.tour.dismiss_button.click()
        app.processEvents()
        assert not win.tour.isVisible()
    finally:
        win.close()
        app.processEvents()


def test_clean_key_and_zero_dollar_verify_key(monkeypatch):
    assert ai_services.clean_key('  "Bearer sk-ant-api03-abc123"  ') == "sk-ant-api03-abc123"
    assert ai_services.clean_key("ANTHROPIC_API_KEY='sk-ant-api03-xyz'") == "sk-ant-api03-xyz"
    assert ai_services.service_for("typo-not-a-key") is None
    assert ai_services.PRESETS["openrouter"]["model"]

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_GET(self):
            if self.headers.get("x-api-key") == "sk-ant-good":
                self.send_response(200)
                self.end_headers()
                self.wfile.write(b'{"data": [{"id": "claude-opus-5-5"}, {"id": "claude-fable-5-2"}]}')
            else:
                self.send_response(401)
                self.end_headers()
                self.wfile.write(b'{"error": {"message": "invalid x-api-key"}}')

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        monkeypatch.setattr(ai_services, "ANTHROPIC_URL", f"http://127.0.0.1:{server.server_port}")
        ok, msg = ai_services.verify_key("sk-ant-good", {"provider": "anthropic", "name": "Anthropic", "base_url": ""})
        assert ok and "Verified with Anthropic" in msg and "may use 2 models" in msg
        assert ai_services.listed({"provider": "anthropic"}) == ["claude-fable-5-2", "claude-opus-5-5"]   # kept for pick
        ok2, msg2 = ai_services.verify_key("sk-ant-bad", {"provider": "anthropic", "name": "Anthropic", "base_url": ""})
        assert not ok2 and "did not accept the API key" in msg2
    finally:
        server.shutdown()
        server.server_close()
        thread.join(5)
