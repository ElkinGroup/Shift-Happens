"""Spectrum from a picture, on a hand-written reply in the form the schema fixes: no picture was
read live."""
import base64
import json
import threading
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from reactionnmr import consult, spectrum_picture
from reactionnmr.analysis import AnalysisController
from reactionnmr.example import unpack_example
from reactionnmr.store import Store

REPLY = (Path(__file__).parents[1] / "fixtures" / "consult" / "picture_reply.json").read_text(encoding="utf-8")
PNG = base64.b64decode("iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg==")


class Stream:
    def __init__(self, text, stop_reason="end_turn"):
        self.text, self.request_id, self.closed = text, "req_picture", threading.Event()
        self.final = SimpleNamespace(stop_reason=stop_reason, model=spectrum_picture.MODEL,
                                     usage=SimpleNamespace(input_tokens=1650, output_tokens=900))

    def __enter__(self):
        return self

    def __exit__(self, *error):
        return False

    @property
    def text_stream(self):
        yield from (self.text[start:start + 50] for start in range(0, len(self.text), 50))

    def get_final_message(self):
        return self.final

    def close(self):
        self.closed.set()


class Client:
    def __init__(self, stream):
        self.requests, self._stream = [], stream
        self.messages = SimpleNamespace(stream=lambda **request: self.requests.append(request) or self._stream)


def read(text, stop_reason="end_turn"):
    client = Client(Stream(text, stop_reason))
    return client, spectrum_picture.begin(PNG, "image/png", "key", client=client).result()


def test_the_picture_goes_to_opus_with_the_schema_and_its_peaks_become_a_spectrum_marked_as_read(tmp_path):
    client, outcome = read(REPLY)
    request, = client.requests
    assert request["model"] == "claude-opus-5-5" and request["output_config"]["effort"] == "medium"
    assert request["output_config"]["format"] == {"type": "json_schema", "schema": spectrum_picture.SCHEMA}
    image, question = request["messages"][0]["content"]
    assert image["type"] == "image" and image["source"]["media_type"] == "image/png" and base64.b64decode(image["source"]["data"]) == PNG
    assert "Do not write out your reasoning" in question["text"]
    assert outcome["status"] == "answered" and outcome["message"].startswith("The LLM read 8 peaks of a 1H spectrum from 10.5 to -0.5 ppm")
    assert outcome["problems"] == ["The LLM notes: the region below 1 ppm is cut off at the picture's edge."]
    with Store(unpack_example(tmp_path / "tarragon.rnmr", "tarragon")) as store:
        path = spectrum_picture.keep(store, outcome, PNG, ".png", "From the SI")
        added = AnalysisController(store).import_path(path)["experiment_ids"]
        experiment = store.get("experiment", added[0])
        assert experiment["name"] == "From the SI (read from a picture)" and experiment["kind"] == "1H"
        assert experiment["from_picture"]["request_id"] == "req_picture" and (Path(store.path) / experiment["from_picture"]["picture"]).read_bytes() == PNG
        assert experiment["from_picture"]["dollars"] == pytest.approx((1650 * 4 + 900 * 20) / 1e6)   # Opus 5.5: $4 / $20
        axis, data = store.read_array(experiment["axes"][0]["values_hash"]), store.read_array(experiment["data_hash"])
        assert axis[0] == 10.5 and axis[-1] == -0.5 and experiment["axes"][0]["frequency_mhz"] == 400
        tallest = axis[np.argmax(data)]
        assert abs(tallest - 3.806) < 1e-3 and data.max() == pytest.approx(100, rel=.02)
        assert "read by a model from a picture of the spectrum, not measured here" in consult.question(consult.packet(store))
    line, = consult.calls()
    assert line["kind"] == "picture" and line["model"] == "claude-opus-5-5" and "most" not in line


def test_a_reading_that_cannot_be_right_is_refused_and_doubts_are_noted():
    good = json.loads(REPLY)
    assert spectrum_picture.check(good)["refused"] == []
    backwards = dict(good, axis_left_ppm=-0.5, axis_right_ppm=10.5)
    assert "falls from left to right" in spectrum_picture.check(backwards)["refused"][0]
    assert "lies outside what a 1H spectrum can show" in spectrum_picture.check(dict(good, axis_left_ppm=220, axis_right_ppm=0))["refused"][0]
    outside = dict(good, peaks=good["peaks"] + [{"ppm": 12.4, "height": 5}])
    assert spectrum_picture.check(outside)["refused"] == ["1 peak (12.4 ppm) lies outside the axis read, 10.5 to -0.5 ppm."]
    assert "1H, 13C, 19F and 31P spectra only" in spectrum_picture.check(dict(good, nucleus="other"))["refused"][0]
    assert spectrum_picture.check(dict(good, peaks=[]))["refused"] == ["No peak was read."]
    noted = spectrum_picture.check(dict(good, frequency_mhz=None, problem=""))["noted"]
    assert noted == ["The picture prints no spectrometer frequency; 400 MHz is assumed."]
    _, outcome = read(json.dumps(backwards))
    assert outcome["status"] == "rejected" and outcome["message"].startswith("The reading was not added: The axis was read from -0.5")


def test_a_picture_that_is_no_spectrum_a_refusal_and_a_picture_too_large_add_nothing():
    _, outcome = read(json.dumps({"readable": False, "problem": "this is a photo of a TLC plate", "nucleus": "other",
                                  "frequency_mhz": None, "solvent": "", "axis_left_ppm": 0, "axis_right_ppm": 0, "peaks": []}))
    assert outcome["status"] == "unreadable" and outcome["message"].endswith("this is a photo of a TLC plate.")
    _, outcome = read("", "refusal")
    assert outcome["status"] == "declined" and outcome["reading"] is None
    with pytest.raises(ValueError, match="the limit is 5 MB"):
        spectrum_picture.begin(b"x" * (spectrum_picture.MOST_BYTES + 1), "image/png", "key")
    with pytest.raises(ValueError, match="PNG, JPEG"):
        spectrum_picture.begin(PNG, "image/tiff", "key")
    outcome = spectrum_picture.begin(PNG, "image/png", None).result()   # no key: nothing sent, one sentence
    assert outcome["status"] == "failed" and outcome["message"] == "No API key is stored for the consultation."


def test_a_reply_pasted_from_a_chat_is_read_as_the_key_route_reads_it():
    """Everything works just as well with the copy and paste mode."""
    saved = (Path(__file__).parents[1] / "fixtures" / "consult" / "picture_reply.json").read_text(encoding="utf-8")
    pasted = spectrum_picture.pasted("Here is the reading:\n```json\n" + saved + "\n```\nLet me know if you need more.")
    assert pasted["status"] == "answered" and pasted["model"] is None and pasted["request_id"] is None
    assert pasted["reading"] == json.loads(saved) and pasted["message"].startswith("The reply read 8 peaks of a 1H spectrum")
    assert spectrum_picture.snapshot(pasted["reading"], pasted)["from_picture"]["model"] is None   # no model claimed for it
    assert spectrum_picture.pasted("I cannot see a spectrum.")["status"] == "failed"
    assert spectrum_picture.pasted('{"readable": false, "problem": "a photo of a cat"}')["message"].endswith("a photo of a cat.")
    assert "Reply with JSON and nothing else, in exactly this form:\n{\"readable\": true" in spectrum_picture.PASTE_QUESTION
    assert spectrum_picture.PASTE_QUESTION.startswith(spectrum_picture.ASK)   # the same question as the key route sends
