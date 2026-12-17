"""A spectrum from a picture: a screenshot or photo of a 1D NMR spectrum read by Claude Opus 5.5 into a peak list.

A screenshot or a photo can stand in for a spectrum's file: the model turns it into a spectrum.
Offered only with the chemist's stored API key; the picture goes to Anthropic, nothing else does.

``begin`` sends the picture and returns at once; ``Reading.result`` gives ``{"status", "message", "reading",
"problems", ...}``: the model's reading (nucleus, frequency, solvent, the axis ends, the peaks with their heights)
and what the checks here found wrong with it. ``snapshot`` turns a reading that passed into a spectrum the app imports
as any other: a sum of narrow lines at the peaks read, named "... (read from a picture)" and carrying
``from_picture``, so that it never passes for measured data in the viewer, the report or the consultation. No Qt.
"""
from __future__ import annotations

import base64
import json
import threading
import time
from pathlib import Path

import numpy as np

from . import ai_services

MODEL = "claude-opus-5-5"
EFFORT = "medium"
MAX_TOKENS = 16000
TIME_LIMIT_S = 120
MOST_BYTES = 5 * 1024 * 1024        # the API's limit for one image
MEDIA = {"image/png", "image/jpeg", "image/gif", "image/webp"}
MARK = "read from a picture"
POINTS = 65536
LINE_HZ = 1.2                         # width of each drawn line
ASSUMED_MHZ = {"1H": 400., "13C": 100., "19F": 376., "31P": 162.}   # when the picture prints no frequency
# Shifts a spectrum of each nucleus can show, in ppm (wider than any common reference range).
RANGES = {"1H": (-5., 20.), "13C": (-30., 260.), "19F": (-320., 120.), "31P": (-300., 300.)}
NUCLEI = ("1H", "13C", "19F", "31P", "other")

ASK = """\
This is a picture of a one-dimensional NMR spectrum: a screenshot or a photo. Read it as data.
- nucleus: the nucleus of the spectrum (1H, 13C, 19F or 31P), from its title or its shift range; "other" for another.
- frequency_mhz: the spectrometer frequency if the picture prints it, else null. solvent: as printed, else "".
- axis_left_ppm and axis_right_ppm: the shift at the left and at the right end of the drawn x axis, read from its \
ticks.
- peaks: every peak drawn. ppm: its position, from a printed peak label when there is one, else read against the \
axis ticks; height: its height with the tallest peak = 100. Give each resolved line of a multiplet as its own peak. \
Do not add a peak that is not drawn, and do not infer shifts from chemistry.
- readable: false when the picture is not an NMR spectrum or its axis cannot be read; then say why in problem. \
problem: otherwise anything that makes the reading uncertain (a cut-off axis, a blurred region), or "".
Do not write out your reasoning or any text outside the JSON."""

SCHEMA = {"type": "object", "additionalProperties": False,
          "required": ["readable", "problem", "nucleus", "frequency_mhz", "solvent", "axis_left_ppm", "axis_right_ppm", "peaks"],
          "properties": {"readable": {"type": "boolean"}, "problem": {"type": "string"},
                         "nucleus": {"type": "string", "enum": list(NUCLEI)},
                         "frequency_mhz": {"anyOf": [{"type": "number"}, {"type": "null"}]},
                         "solvent": {"type": "string"}, "axis_left_ppm": {"type": "number"}, "axis_right_ppm": {"type": "number"},
                         "peaks": {"type": "array", "items": {"type": "object", "additionalProperties": False,
                                                              "required": ["ppm", "height"],
                                                              "properties": {"ppm": {"type": "number"}, "height": {"type": "number"}}}}}}

# Anthropic's published prices in US dollars per million tokens (as of 2026-11-03), checked 2026-11-22.
# A picture of up to 1568 px on its long edge is about 1,600 tokens in; the reply about 300 to 3,000 out with the
# thinking (a guess: none was measured).
PRICE = {"input": 4.00, "output": 20.00, "checked": "2026-11-22"}
TOKENS_IN, TOKENS_OUT = (1700, 2200), (300, 3000)


def estimate(price=PRICE, tokens_in=TOKENS_IN, tokens_out=TOKENS_OUT) -> dict:
    """What reading one picture would cost, as ``consult.estimate`` gives it: ``{"low", "high", "words", "basis"}``;
    ``scheme_picture`` gives its own model's price and tokens."""
    from .consult import money_range
    low = (tokens_in[0] * price["input"] + tokens_out[0] * price["output"]) / 1e6
    high = (tokens_in[1] * price["input"] + tokens_out[1] * price["output"]) / 1e6
    return {"low": low, "high": high, "words": money_range(low, high),
            "basis": f"An estimate: about {tokens_in[0]:,}–{tokens_in[1]:,} tokens in for the picture and the question, and "
                     f"{tokens_out[0]:,}–{tokens_out[1]:,} out (a guess: none was measured yet); ${price['input']:g} and "
                     f"${price['output']:g} per million tokens in and out (checked {price['checked']})."}


# ---- the call --------------------------------------------------------------------------------------------------

class Reading:
    """One picture on its way to Claude, read in a thread of its own; like ``consult.Consultation``. It asks ``ask``
    with the reply held to ``schema`` and read by ``read`` (``reply`` here; ``scheme_picture`` asks its own), of
    ``model`` (Claude Opus 5.5 at medium effort here; ``scheme_picture`` names a faster one, with its thinking off).

    ``result`` waits at most ``time_limit`` seconds after the start and returns ``{"status", "message", "reading",
    "problems", "text", "seconds", "input_tokens", "output_tokens", "request_id", "model"}``; ``status`` is
    "answered", "unreadable" (the model could not read a spectrum), "rejected" (the checks here refused its
    reading), "declined", "cut off", "timed out", "cancelled" or "failed". Nothing is raised and nothing is sent twice.
    """

    def __init__(self, picture: bytes, media_type: str, key, time_limit=TIME_LIMIT_S, client=None, ask=ASK, schema=SCHEMA,
                 read=None, model=None):
        self._limit, self._schema, self._reader = time_limit, schema, read or reply
        model = model or {"id": MODEL, "effort": EFFORT, "max_tokens": MAX_TOKENS}
        self._chosen = ai_services.current()   # Opus 5.5's equal on this key reads the picture, or the chemist's own
        picked = ai_services.pick("picture", model["effort"], self._chosen)
        self._model = dict(model, id=picked["model"], effort=picked["effort"], name=ai_services.name(self._chosen, picked["model"]))
        self._parts, self._final, self._error, self._stream, self._outcome, self._request_id = [], None, None, None, None, None
        self._done, self._cancel = threading.Event(), threading.Event()
        self._started = self._ended = time.monotonic()
        content = [{"type": "image", "source": {"type": "base64", "media_type": media_type,
                                                "data": base64.standard_b64encode(picture).decode("ascii")}},
                   {"type": "text", "text": ask}]
        threading.Thread(target=self._send, args=(content, key, client), name="picture", daemon=True).start()

    def _send(self, content, key, client):
        try:
            if client is None:
                if not key:
                    raise ai_services.Missing("no key")
                client = ai_services.client(key, self._limit, chosen=self._chosen, model_=self._model["id"])
            model = self._model
            with client.messages.stream(model=model["id"], max_tokens=model["max_tokens"], messages=[{"role": "user", "content": content}],
                                        output_config={"effort": model["effort"], "format": {"type": "json_schema", "schema": self._schema}},
                                        **({"thinking": model["thinking"]} if model.get("thinking") else {})) as stream:
                self._stream, self._request_id = stream, stream.request_id
                for piece in stream.text_stream:
                    self._parts.append(piece)
                self._final = stream.get_final_message()
        except Exception as error:   # said in one sentence by result()
            self._error = error
        finally:
            self._ended = time.monotonic()
            self._done.set()

    def cancel(self):
        self._cancel.set()

    def ready(self) -> bool:
        return self._done.is_set() or self._cancel.is_set() or time.monotonic() - self._started > self._limit

    def result(self, cancelled=lambda: False) -> dict:
        if self._outcome is None:
            stopped = None
            while not self._done.wait(.1):
                stopped = ("cancelled" if self._cancel.is_set() or cancelled()
                           else "timed out" if time.monotonic() - self._started > self._limit else None)
                if stopped:
                    self._ended = time.monotonic()
                    try:
                        self._stream.close()
                    except Exception:
                        pass
                    break
            self._outcome = self._read(stopped)
        return self._outcome

    def _read(self, stopped):
        from .consult import _failure
        final, text = None if stopped else self._final, "".join(self._parts)
        usage = getattr(final, "usage", None)
        outcome = {"status": stopped, "text": text, "reading": None, "problems": [], "seconds": self._ended - self._started,
                   "input_tokens": getattr(usage, "input_tokens", None), "output_tokens": getattr(usage, "output_tokens", None),
                   "request_id": self._request_id, "model": getattr(final, "model", None) or self._model["id"]}
        if stopped == "cancelled":
            return dict(outcome, message="The reading of the picture was cancelled.")
        if stopped:
            return dict(outcome, message=f"The reading of the picture was stopped at its time limit of {self._limit:.0f} s.")
        if self._error is not None or final is None:
            return dict(outcome, status="failed", message=_failure(self._error, self._model["name"], self._chosen["name"]))
        reason = getattr(final, "stop_reason", None)
        if reason == "refusal":
            return dict(outcome, status="declined", message=f"{ai_services.first(self._model['name'])} declined to read this picture.")
        if reason == "max_tokens":
            return dict(outcome, status="cut off", message="The reading was cut off at its length limit; nothing was added.")
        return dict(outcome, **self._reader(text, ai_services.first(self._model["name"]), f" in {outcome['seconds']:.0f} s"))


def reply(text: str, who: str = "The reply", took: str = "") -> dict:
    """What a reply to ``ASK`` holds, for both routes: ``{"status", "reading", "problems", "message"}``, ``status``
    "answered", "unreadable" (no spectrum could be read), "rejected" (``check`` refused the reading) or "failed" (no
    reading in the text). A pasted reply may carry prose or a code fence around its JSON."""
    from .consult import _whole

    reading = _whole(text, "peaks") or _whole(text, "readable")
    if not reading:
        return {"status": "failed", "reading": None, "problems": [], "message": "The reply could not be read as a peak list; nothing was added."}
    if not reading.get("readable", True):
        return {"status": "unreadable", "reading": reading, "problems": [],
                "message": f"{who} could not read a spectrum in this picture: {reading.get('problem') or 'no reason given'}."}
    try:
        problems = check(reading)
    except (KeyError, TypeError, ValueError):   # a field missing or of the wrong kind in a hand-pasted reply
        return {"status": "failed", "reading": None, "problems": [], "message": "The reply lacks part of the peak list; nothing was added."}
    if problems["refused"]:
        return {"status": "rejected", "reading": reading, "problems": problems["refused"] + problems["noted"],
                "message": "The reading was not added: " + " ".join(problems["refused"])}
    peaks = len(reading["peaks"])
    return {"status": "answered", "reading": reading, "problems": problems["noted"],
            "message": f"{who} read {peaks} peak{'' if peaks == 1 else 's'} of a {reading['nucleus']} spectrum from "
                       f"{reading['axis_left_ppm']:g} to {reading['axis_right_ppm']:g} ppm{took}."
                       + (" " + " ".join(problems["noted"]) if problems["noted"] else "")}


# By copy and paste the chemist attaches the picture in a new Claude chat with this question; the chat has no schema
# to hold the answer to, so the question gives the form.
FORM = ('{"readable": true, "problem": "", "nucleus": "1H", "frequency_mhz": 400, "solvent": "CDCl3", "axis_left_ppm": 10, '
        '"axis_right_ppm": 0, "peaks": [{"ppm": 7.26, "height": 100}]}')
PASTE_QUESTION = ASK + "\nReply with JSON and nothing else, in exactly this form:\n" + FORM


def pasted(text: str) -> dict:
    """The outcome of a reply pasted from a chat, in the form ``Reading.result`` gives (no model, tokens or request
    id: nothing was sent from here)."""
    return dict(reply(text), text=text, seconds=None, input_tokens=None, output_tokens=None, request_id=None, model=None)


def begin(picture: bytes, media_type: str, key, time_limit=TIME_LIMIT_S, client=None, ask=ASK, schema=SCHEMA, read=None,
          model=None) -> Reading:
    """Send one picture to be read (``ask``, held to ``schema``, the reply read by ``read``, by ``model``: a spectrum's
    by Claude Opus 5.5 by default); returns at once. A picture the API would refuse raises ``ValueError`` here, before
    anything is sent."""
    if media_type not in MEDIA:
        raise ValueError("Use a PNG, JPEG, GIF or WebP picture.")
    if len(picture) > MOST_BYTES:
        raise ValueError(f"The picture is {len(picture) / 2 ** 20:.1f} MB; the limit is 5 MB. Crop it or save it as a JPEG.")
    return Reading(picture, media_type, key, time_limit, client, ask, schema, read, model)


# ---- what is read --------------------------------------------------------------------------------------------

def check(reading: dict) -> dict:
    """What is wrong with a reading: ``{"refused": [sentence], "noted": [sentence]}``. A refused reading is not added.

    Refused: a nucleus the app does not read (only 1H, 13C, 19F and 31P), axis ends that are equal, not finite, or
    increase from left to right (an NMR axis runs from high shift on the left to low on the right), ends outside the
    range the nucleus can show, no peak, or a peak that is not finite or lies outside the axis it was read from.
    Noted, and added with the spectrum's record: no frequency printed (one is assumed), heights outside 0–100, peaks
    read twice, and the model's own remark on what is uncertain."""
    refused, noted = [], []
    nucleus = reading.get("nucleus")
    left, right = reading.get("axis_left_ppm"), reading.get("axis_right_ppm")
    if nucleus not in RANGES:
        refused.append("The app reads 1H, 13C, 19F and 31P spectra only, and this one was read as another nucleus.")
    ends = [value for value in (left, right) if isinstance(value, (int, float)) and np.isfinite(value)]
    if len(ends) < 2:
        refused.append("The ends of the ppm axis could not be read.")
    elif left <= right:
        refused.append(f"The axis was read from {left:g} ppm on the left to {right:g} ppm on the right; an NMR axis "
                       "falls from left to right, so the reading cannot be trusted.")
    elif nucleus in RANGES and (right < RANGES[nucleus][0] or left > RANGES[nucleus][1]):
        refused.append(f"The axis, {left:g} to {right:g} ppm, lies outside what a {nucleus} spectrum can show "
                       f"({RANGES[nucleus][1]:g} to {RANGES[nucleus][0]:g} ppm).")
    peaks = reading.get("peaks") or []
    if not peaks:
        refused.append("No peak was read.")
    shifts = [peak.get("ppm") for peak in peaks]
    if any(not isinstance(value, (int, float)) or not np.isfinite(value) for value in shifts):
        refused.append("A peak was read without a shift.")
    elif len(ends) == 2 and left > right:
        margin = .02 * (left - right)
        outside = [value for value in shifts if not right - margin <= value <= left + margin]
        if outside:
            refused.append(f"{len(outside)} peak{'' if len(outside) == 1 else 's'} ({', '.join(f'{value:g}' for value in outside[:3])} ppm) "
                           f"lie{'s' if len(outside) == 1 else ''} outside the axis read, {left:g} to {right:g} ppm.")
    if refused:
        return {"refused": refused, "noted": noted}
    if not reading.get("frequency_mhz"):
        noted.append(f"The picture prints no spectrometer frequency; {ASSUMED_MHZ[nucleus]:g} MHz is assumed.")
    heights = [peak.get("height") for peak in peaks]
    if any(not isinstance(value, (int, float)) or not 0 <= value <= 100.5 for value in heights):
        noted.append("Some heights were read outside 0–100; they are scaled so that the tallest is 100.")
    places = 3 if nucleus == "1H" else 2
    if len({round(value, places) for value in shifts}) < len(shifts):
        noted.append("Some peaks were read twice at one shift; each is drawn once.")
    if str(reading.get("problem") or "").strip():
        noted.append(f"The LLM notes: {reading['problem'].strip().rstrip('.')}.")
    return {"refused": refused, "noted": noted}


def snapshot(reading: dict, outcome: dict | None = None, name: str = "") -> dict:
    """A reading that passed ``check`` as a spectrum the app imports (the JSON form ``AnalysisController.import_file``
    reads): a line of ``LINE_HZ`` width at each peak read, its height as read, on ``POINTS`` points spanning the axis
    the picture shows. Its name ends in "(read from a picture)" and ``from_picture`` keeps the reading, the model,
    the request id and the problems noted, so the spectrum is never taken for a measured one."""
    nucleus = reading["nucleus"]
    frequency = float(reading.get("frequency_mhz") or ASSUMED_MHZ[nucleus])
    left, right = float(reading["axis_left_ppm"]), float(reading["axis_right_ppm"])
    axis = np.linspace(left, right, POINTS)
    width = max(LINE_HZ / frequency, 3 * (left - right) / POINTS)   # half width at half height in ppm, at least 3 points
    peaks = {round(float(peak["ppm"]), 4): float(peak.get("height") or 0.) for peak in reading["peaks"]}
    tallest = max((abs(height) for height in peaks.values()), default=0.) or 1.
    data = np.zeros(POINTS)
    for ppm, height in peaks.items():
        data += (max(0., height) / tallest * 100) / (1 + ((axis - ppm) / width) ** 2)
    title = name or f"{nucleus} spectrum"
    record = {"model": (outcome or {}).get("model", MODEL), "request_id": (outcome or {}).get("request_id"),   # None: pasted
              "reading": reading, "problems": list((outcome or {}).get("problems") or [])}
    return {"kind": nucleus, "name": f"{title} ({MARK})", "source_name": MARK, "from_picture": record,
            "solvent": str(reading.get("solvent") or "").strip() or None,
            "axes": [{"isotope": nucleus, "values": axis.tolist(), "frequency_mhz": frequency,
                      "reference_convention": "As printed on the picture"}],
            "data": data.tolist(), "feature_kind": "line_peaks", "features": []}


def keep(store, outcome: dict, picture: bytes, suffix: str, name: str = "") -> Path:
    """Save the picture and its spectrum in the experiment's folder (``pictures``), and return the spectrum's JSON
    file for ``Session.import_paths``; the cost goes on this computer's ledger of calls."""
    from .consult import _record_cost
    from .models import new_id
    folder = Path(store.path) / "pictures"
    folder.mkdir(exist_ok=True)
    stem = new_id()
    (folder / f"{stem}{suffix}").write_bytes(picture)
    spectrum = snapshot(outcome["reading"], outcome, name)
    spectrum["from_picture"]["picture"] = f"pictures/{stem}{suffix}"
    spectrum["from_picture"]["dollars"] = _record_cost(outcome, ASK, "picture")
    path = folder / f"{stem}.json"
    path.write_text(json.dumps(spectrum), encoding="utf-8")
    return path
