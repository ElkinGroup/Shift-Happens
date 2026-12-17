"""Upload scheme from image: the page read by the fast model, drawn, and confirmed before anything is added."""
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest
from PySide6.QtCore import Qt
from PySide6.QtGui import QColor, QImage
from PySide6.QtWidgets import QApplication, QLabel

from reactionnmr import batch, consult, scheme_picture
from reactionnmr.ui.workbench import consult_widgets
from reactionnmr.ui.workbench.scheme_image import SchemeImageDialog, jpeg

REPLY = (Path(__file__).parents[1] / "fixtures" / "consult" / "scheme_picture_reply.json").read_text(encoding="utf-8")


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


class Stream:
    """A stand-in for the API's stream: no call leaves this computer."""
    request_id = "req_page"
    final = SimpleNamespace(stop_reason="end_turn", model="claude-opus-5-5", usage=SimpleNamespace(input_tokens=1900, output_tokens=700))
    text_stream = [REPLY]

    def __enter__(self):
        return self

    def __exit__(self, *error):
        return False

    def get_final_message(self):
        return self.final

    def close(self):
        pass


def page(width=3000, height=2000) -> QImage:
    image = QImage(width, height, QImage.Format.Format_ARGB32)
    image.fill(QColor(0, 0, 0, 0))                      # a screenshot with transparency
    return image


def test_the_page_goes_as_a_small_jpeg_on_white():
    data, media = jpeg(page())
    read = QImage.fromData(data)
    assert media == "image/jpeg" and data[:2] == b"\xff\xd8" and max(read.width(), read.height()) == 1568
    assert read.pixelColor(10, 10).lightness() > 250    # transparent became white, not black


def test_a_page_is_read_drawn_and_added_only_once_the_chemist_accepts(app, no_stored_credentials, isolated_settings):
    no_stored_credentials["anthropic"] = "sk-ant-test"
    consult_widgets.choose("key")
    sent = []
    dialog = SchemeImageDialog(client=SimpleNamespace(messages=SimpleNamespace(stream=lambda **request: sent.append(request) or Stream())))
    assert dialog.windowTitle() == "Upload scheme from image" and "The LLM reads" in dialog.findChildren(QLabel)[0].text()
    assert dialog.cost.text() == "Reading one picture costs about 3–5 cents."
    assert dialog.take(page()) and dialog.picture[1] == "image/jpeg" and dialog.confirm.isHidden()
    chosen = []
    dialog.chosen.connect(chosen.append)
    dialog.read()
    assert dialog.status.text() == "Sent to the LLM; reading the page…"
    pause = threading.Event()
    for _ in range(100):
        app.processEvents()
        if dialog.outcome is not None:
            break
        pause.wait(.05)
    request, = sent                                       # Opus at low effort (it refuses thinking off), the schema
    assert request["model"] == "claude-opus-5-5" and "thinking" not in request
    assert request["output_config"]["effort"] == "low" and request["output_config"]["format"]["schema"] == scheme_picture.SCHEMA
    assert request["messages"][0]["content"][0]["source"]["media_type"] == "image/jpeg"

    # Is this correct? The scheme drawn: starting material, the arrow with the reagents over it and the solvent and
    # conditions under it, the product; the table stays shut until Edit.
    assert not dialog.confirm.isHidden() and dialog.review.isHidden() and dialog.add_button.isHidden()
    over, under = (dialog.drawing.findChild(QLabel, name).text() for name in ("over", "under"))
    assert over == "Ph3P=CHCO2Me (0.60 mmol, 1.2 equiv) ?\nXq-7 ?" and under == "DCM (2.0 mL)\nrt\n16 h\nN2"
    words = [label.text() for label in dialog.drawing.findChildren(QLabel)]
    assert words.index("benzaldehyde") < words.index(over) < words.index("methyl cinnamate")
    assert "0.50 mmol, 1 equiv" in words
    assert dialog.extra.text() == "Internal standard: TMB (0.10 mmol)\nWorkup: filtered through silica"
    assert not dialog.accept_button.isEnabled() and dialog.settle.text().startswith("2 compounds marked ? still need a structure")
    assert chosen == [] and consult.calls() == []                         # nothing taken, nothing recorded

    dialog.edit_button.click()                                             # Edit: the table, and the drawing follows it
    table = dialog.table
    assert not dialog.review.isHidden() and dialog.edit_button.text() == "Done editing"
    table.itemClicked.emit(table.item(1, dialog.CHECK))                    # the ylide confirmed against the page
    table.item(5, dialog.USE).setCheckState(Qt.CheckState.Unchecked)       # the unreadable one left out
    dialog.fields["temperature"].setText("0 °C to rt")
    dialog._usable()
    assert dialog.accept_button.isEnabled() and dialog.settle.text() == ""
    assert dialog.drawing.findChild(QLabel, "over").text() == "Ph3P=CHCO2Me (0.60 mmol, 1.2 equiv)"
    assert dialog.drawing.findChild(QLabel, "under").text().startswith("DCM (2.0 mL)\n0 °C to rt")
    dialog.accept_button.click()                                           # Accept: only now is the scheme taken
    text, = chosen
    read = batch.read_scheme(text)
    assert [item["name"] for item in read["compounds"]] == ["benzaldehyde", "Ph3P=CHCO2Me", "DCM", "methyl cinnamate", "TMB"]
    assert read["conditions"].startswith("0 °C to rt; 16 h")
    call, = consult.calls()
    assert call["kind"] == "picture" and call["model"] == "claude-opus-5-5" and call["dollars"] == pytest.approx((1900 * 4. + 700 * 20.) / 1e6)


def test_cancel_adds_nothing(app, isolated_settings):
    consult_widgets.choose("paste")
    dialog = SchemeImageDialog()
    dialog.take(page(600, 400))
    dialog.reply.setPlainText(REPLY)
    dialog.read()
    chosen = []
    dialog.chosen.connect(chosen.append)
    assert not dialog.confirm.isHidden()
    dialog.cancel_button.click()
    assert chosen == [] and dialog.result() == dialog.DialogCode.Rejected and consult.calls() == []
