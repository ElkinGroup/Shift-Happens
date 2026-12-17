"""A scheme from a picture: a photo or screenshot of a lab notebook page read by Claude Opus 5.5 into a reaction.

The scheme can be given as an image or a screenshot of a lab notebook page: one API call reads it, as fast as
possible, and the chemist is asked whether the reading is correct once it is done. Sent the way ``spectrum_picture`` sends a spectrum (the
same call, cost line and copy-and-paste route); only the picture goes to Anthropic. By ``MODEL`` (Claude Opus 5.5 at
low effort, a reply held to ``SCHEMA``, streamed): on a real notebook page (2026-11-30, one call each) Claude Haiku
5.5 read the table in 14 s but transcribed no drawn structure, Opus 5.5 read the drawings and 6 of 9 compounds
settled in 16.5 s (about 4 cents; the question was changed between the two calls, so the gain is not the model's
alone). Opus was chosen. The review the chemist confirms (``ui.workbench.scheme_image``) catches its mistakes. A misread name or drawing shows there,
and a structure is never taken unchecked (``resolve``).

``begin`` sends the picture and returns at once; ``Reading.result`` gives ``{"status", "message", "reading", ...}``.
The reading names each compound as written, with its role, amount and equivalents, and a SMILES only where the model
can give one. Nothing in it is trusted: ``resolve`` checks each compound here (RDKit for a SMILES, the app's name and
CAS table for a name) and flags what could not be turned into a structure with confidence; the chemist reviews and
edits every field before anything is added. ``scheme_text`` writes the reviewed reaction in the form of a batch
bundle's ``scheme.txt``, which the app already takes into an experiment: the roles and names
as the reaction and its compounds, the conditions with the amounts and equivalents on the reaction's conditions (where
``batch.loading_mmol`` and ``batch.standard_mmol`` read them), and the internal standard. No Qt.
"""
from __future__ import annotations

import re

from . import spectrum_picture

MARK = "read from a picture"
MODEL = "claude-opus-5-5"
# Low effort: the reading is copying out what the page says, and every part of it is checked in the review. Claude
# Opus 5.5 refuses thinking switched off (a 400 at every effort), so effort is its only setting.
CALL = {"id": MODEL, "effort": "low", "max_tokens": 4000}
# One picture in (up to 1568 px on its long edge) with the question; out, the JSON of one reaction. Measured on one real
# page (2026-11-30): 3,856 tokens in, 1,133 out.
TOKENS_IN, TOKENS_OUT = (3600, 4400), (800, 1800)


def estimate() -> dict:
    from .consult import PRICES
    return spectrum_picture.estimate(PRICES[MODEL], TOKENS_IN, TOKENS_OUT)


ROLES = ("starting material", "reagent", "catalyst", "solvent", "product", "internal standard")   # batch.ROLES' words
CONDITIONS = ("temperature", "time", "light", "atmosphere", "workup", "other")

ASK = """\
This is a picture of a lab notebook page, or a screenshot, with one chemical reaction. Read it as data.
- title: the reaction's title or notebook code as written, else "".
- compounds: every compound of the reaction, each once: the starting materials, reagents, catalysts, solvents, the \
product if one is drawn or named, and the internal standard if one is named. A structure drawn in the scheme and a \
name in the table of amounts are one compound when they are the same thing (the table names the drawn starting \
material): give it once, with the name, the SMILES and the amount together.
  role: one of "starting material", "reagent", "catalyst", "solvent", "product", "internal standard".
  name: only the words written on the page for it (a name or abbreviation), nothing added; "" when none is written.
  usual_name: the compound's usual name when the written one is misspelled, shorthand or a trade name (written \
"benzafibrate": "bezafibrate"), else "".
  smiles: for a drawn structure, your reading of the drawing, even when a part is unclear (then certain is false); \
for a compound only named, its SMILES when the name fixes the structure; else "". A chemist checks every structure \
before it is used.
  drawn: true when a structure is drawn on the page for it.
  certain: true only when you are sure the SMILES is the compound written on the page.
  note: any doubt about this compound in a few words (another reading of the handwriting, a part of the drawing you \
could not read), else "". Doubts go here, never in name.
  amount: the amount as written (such as "0.50 mmol", "120 mg", "2.0 mL"), else "". equivalents: as written, else null.
- conditions: temperature, time, light (wavelength or lamp), atmosphere, workup, and other conditions, each as \
written, else "".
- readable: false when the picture holds no reaction that can be read; then say why in problem. problem: otherwise \
anything that makes the reading uncertain (handwriting that cannot be read, a part cut off), or "".
Do not write out your reasoning or any text outside the JSON."""

_TEXT = {"type": "string"}
SCHEMA = {"type": "object", "additionalProperties": False,
          "required": ["readable", "problem", "title", "compounds", "conditions"],
          "properties": {
              "readable": {"type": "boolean"}, "problem": _TEXT, "title": _TEXT,
              "compounds": {"type": "array", "items": {
                  "type": "object", "additionalProperties": False,
                  "required": ["role", "name", "usual_name", "smiles", "drawn", "certain", "amount", "equivalents", "note"],
                  "properties": {"role": {"type": "string", "enum": list(ROLES)}, "name": _TEXT, "usual_name": _TEXT,
                                 "note": _TEXT, "smiles": _TEXT,
                                 "drawn": {"type": "boolean"}, "certain": {"type": "boolean"}, "amount": _TEXT,
                                 "equivalents": {"anyOf": [{"type": "number"}, {"type": "null"}]}}}},
              "conditions": {"type": "object", "additionalProperties": False, "required": list(CONDITIONS),
                             "properties": {key: _TEXT for key in CONDITIONS}}}}

FORM = ('{"readable": true, "problem": "", "title": "", "compounds": [{"role": "starting material", "name": "benzaldehyde", '
        '"usual_name": "", "smiles": "O=Cc1ccccc1", "drawn": true, "certain": true, "amount": "0.50 mmol", "equivalents": 1.0, '
        '"note": ""}], '
        '"conditions": {"temperature": "rt", "time": "16 h", "light": "", "atmosphere": "N2", "workup": "", "other": ""}}')
PASTE_QUESTION = ASK + "\nReply with JSON and nothing else, in exactly this form:\n" + FORM


def begin(picture: bytes, media_type: str, key, time_limit=spectrum_picture.TIME_LIMIT_S, client=None):
    """Send one picture to be read (``spectrum_picture.begin``, with this question, by ``CALL``); returns at once."""
    return spectrum_picture.begin(picture, media_type, key, time_limit, client, ask=ASK, schema=SCHEMA, read=reply, model=CALL)


def reply(text: str, who: str = "The reply", took: str = "") -> dict:
    """What a reply to ``ASK`` holds, for both routes: ``{"status", "reading", "problems", "message"}``, ``status``
    "answered", "unreadable" (no reaction could be read) or "failed" (no reading in the text, or a part missing or of
    the wrong kind). A pasted reply may carry prose or a code fence around its JSON. Each compound is checked; a
    reply is never taken in part."""
    from .consult import _whole

    reading = _whole(text, "compounds") or _whole(text, "readable")
    if not reading:
        return {"status": "failed", "reading": None, "problems": [], "message": "The reply could not be read as a reaction; nothing was added."}
    if not reading.get("readable", True):
        return {"status": "unreadable", "reading": reading, "problems": [],
                "message": f"{who} could not read a reaction in this picture: {reading.get('problem') or 'no reason given'}."}
    try:
        reading = _strict(reading)
    except (KeyError, TypeError, ValueError) as error:
        return {"status": "failed", "reading": None, "problems": [], "message": f"The reply is not in the form asked for ({error}); nothing was added."}
    if not reading["compounds"]:
        return {"status": "failed", "reading": None, "problems": [], "message": "No compound was read; nothing was added."}
    problems = [f"{who} notes: {reading['problem'].strip().rstrip('.')}."] if reading["problem"].strip() else []
    count = len(reading["compounds"])
    return {"status": "answered", "reading": reading, "problems": problems,
            "message": f"{who} read {count} compound{'' if count == 1 else 's'}{took}. Check each against the page before you use it."
                       + (" " + " ".join(problems) if problems else "")}


def _strict(reading: dict) -> dict:
    """The reading with every field of the form, each of its kind; raises on one missing or of another kind."""
    def text(value, field):
        if not isinstance(value, str):
            raise TypeError(f"{field} is not text")
        return " ".join(value.split())

    compounds = []
    for item in reading["compounds"]:
        role = text(item["role"], "a role").lower()
        if role not in ROLES:
            raise ValueError(f"the role \"{role}\" is not one of {', '.join(ROLES)}")
        equivalents = item.get("equivalents")
        if equivalents is not None and (isinstance(equivalents, bool) or not isinstance(equivalents, (int, float))):
            raise TypeError("equivalents is not a number")
        compounds.append({"role": role, "name": text(item["name"], "a name"), "smiles": text(item["smiles"], "a SMILES").replace(" ", ""),
                          # a reply in the form before these two fields (a pasted one) still reads
                          "usual_name": text(item.get("usual_name") or "", "a usual name"), "note": text(item.get("note") or "", "a note"),
                          "drawn": bool(item["drawn"]), "certain": bool(item["certain"]), "amount": text(item["amount"], "an amount"),
                          "equivalents": equivalents})
    conditions = {key: text(reading["conditions"][key], key) for key in CONDITIONS}
    return {"readable": True, "problem": text(reading.get("problem") or "", "problem"), "title": text(reading.get("title") or "", "title"),
            "compounds": compounds, "conditions": conditions}


def pasted(text: str) -> dict:
    """The outcome of a reply pasted from a chat, in the form ``Reading.result`` gives (nothing was sent from here)."""
    return dict(reply(text), text=text, seconds=None, input_tokens=None, output_tokens=None, request_id=None, model=None)


# ---- the review ------------------------------------------------------------------------------------------------

def resolve(compound: dict, mine: bool = False) -> dict:
    """``_resolve``, with the reader's own doubt about the compound (its ``note``) after the sentence the review shows."""
    found = _resolve(compound, mine)
    note = (compound.get("note") or "").strip().rstrip(".")
    return dict(found, said=f"{found['said']} The reader notes: {note}.") if note and not mine else found


def _resolve(compound: dict, mine: bool = False) -> dict:
    """What the app makes of one compound read from the page: ``{"smiles", "flagged", "said"}``. ``smiles`` is the
    canonical structure the compound would be listed as ("" for none); ``flagged`` means the chemist has to settle it
    before it can be used; ``said`` is the sentence the review shows.

    A SMILES from the model is shown only once RDKit reads it, and is flagged when the model was not sure of it or the
    name on the page is a compound the app knows with another structure (stereo marks the name does not give aside). Without a SMILES, the name (or a CAS number)
    is looked up in the app's table, whole names only (``batch.resolve``). ``mine``: the chemist wrote the SMILES or
    the name in the review, so it is theirs and only checked for being a structure."""
    from rdkit import Chem, rdBase
    from .batch import resolve as by_name

    with rdBase.BlockLogs():   # a name is tried as SMILES first; then the usual name of a misspelled or shorthand one
        named = next((found for found in (by_name(name)[0] for name in (compound["name"], compound.get("usual_name") or "") if name)
                      if found), None)
        mol = Chem.MolFromSmiles(compound["smiles"]) if compound["smiles"] else None
    if compound["smiles"]:
        if mol is None:
            return {"smiles": "", "flagged": True,
                    "said": "The structure written for it is not one RDKit can read. Write its SMILES, name or CAS number."}
        smiles = Chem.MolToSmiles(mol)
        if mine:
            return {"smiles": smiles, "flagged": False, "said": "As you wrote it."}
        # the same compound when the name's structure is the drawn one but for stereo marks the name does not give
        if named and Chem.MolToSmiles(Chem.MolFromSmiles(named["smiles"]), isomericSmiles=False) != Chem.MolToSmiles(mol, isomericSmiles=False):
            return {"smiles": smiles, "flagged": True,
                    "said": f"The structure read does not match the name \"{compound['name']}\" in the app's table. Choose one."}
        if not compound["certain"]:
            return {"smiles": smiles, "flagged": True,
                    "said": "Read from the " + ("drawing" if compound["drawn"] else "name") + " without certainty. Check it against the page."}
        return {"smiles": smiles, "flagged": False,
                "said": "Name and structure agree." if named else "Read from the " + ("drawing" if compound["drawn"] else "name") + ". Check it against the page."}
    if named:
        return {"smiles": Chem.MolToSmiles(Chem.MolFromSmiles(named["smiles"])), "flagged": False, "said": "Found by its name."}
    return {"smiles": "", "flagged": True,
            "said": "No structure: " + ("the drawing could not be read with confidence" if compound["drawn"] else "the name is not one the app knows")
                    + ". Write its SMILES, name or CAS number."}


def _mmol(amount: str) -> float | None:
    found = re.fullmatch(r"\s*(\d*\.?\d+)\s*mmol\s*", amount or "", re.I)
    return float(found.group(1)) if found else None


def conditions_text(compounds: list[dict], conditions: dict) -> str:
    """The reaction's conditions as one line, as a ``scheme.txt`` gives them: the conditions as written, then each
    compound's amount and equivalents, the internal standard's in the form ``batch.standard_mmol`` reads ("mesitylene
    (0.05 mmol) internal standard"), and, when every starting material has the same amount in mmol, that amount in the
    form ``batch.loading_mmol`` reads ("0.5 mmol of each substrate")."""
    parts = [conditions.get(key, "") for key in ("temperature", "time", "light", "atmosphere")]
    parts.append(f"workup: {conditions['workup']}" if conditions.get("workup") else "")
    parts.append(conditions.get("other", ""))
    for compound in compounds:
        name = compound["name"] or compound["smiles"]
        given = " ".join(filter(None, [compound["amount"], f"({compound['equivalents']:g} equiv)" if compound["equivalents"] is not None else ""]))
        if not given:
            continue
        parts.append(f"{name} ({compound['amount']}) internal standard" if compound["role"] == "internal standard" and compound["amount"]
                     else f"{name} {given}")
    loads = {_mmol(compound["amount"]) for compound in compounds if compound["role"] == "starting material"}
    if len(loads) == 1 and None not in loads:
        parts.append(f"{loads.pop():g} mmol of each substrate")
    return "; ".join(" ".join(part.replace(";", ",").split()) for part in parts if part and part.strip())


def scheme_text(title: str, compounds: list[dict], conditions: dict) -> str:
    """The reviewed reaction as a ``scheme.txt``: each compound ``{"role", "name", "smiles",
    "amount", "equivalents"}`` with a structure, on a line of its role, its SMILES then its name as written."""
    lines = [f"# {MARK}"]
    if title:
        lines.append(f"name: {title}")
    told = conditions_text(compounds, conditions)
    if told:
        lines.append(f"conditions: {told}")
    lines += [f"{compound['role']}: {compound['smiles']} {compound['name']}".rstrip() for compound in compounds if compound["smiles"]]
    return "\n".join(lines) + "\n"
