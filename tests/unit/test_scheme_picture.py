"""Scheme from a picture, on a made-up notebook page's reply in the form the schema fixes: no
picture was read live."""
import json
from pathlib import Path

from reactionnmr import scheme_picture

REPLY = (Path(__file__).parents[1] / "fixtures" / "consult" / "scheme_picture_reply.json").read_text(encoding="utf-8")


def test_a_reply_out_of_form_is_refused_whole_and_a_pasted_one_may_carry_prose():
    reading = json.loads(REPLY)
    wrong_role = dict(reading, compounds=[dict(reading["compounds"][0], role="enzyme")])
    assert scheme_picture.pasted(json.dumps(wrong_role))["status"] == "failed"
    no_amount = dict(reading, compounds=[{key: value for key, value in reading["compounds"][0].items() if key != "amount"}])
    assert scheme_picture.pasted(json.dumps(no_amount))["status"] == "failed"
    text_equivalents = dict(reading, compounds=[dict(reading["compounds"][0], equivalents="one")])
    assert scheme_picture.pasted(json.dumps(text_equivalents))["status"] == "failed"
    assert scheme_picture.pasted(json.dumps(dict(reading, compounds=[])))["status"] == "failed"
    assert scheme_picture.pasted('{"readable": false, "problem": "a picture of a cat", "title": "", "compounds": [], '
                                 '"conditions": {}}')["status"] == "unreadable"
    said = scheme_picture.pasted("Here is the page:\n```json\n" + REPLY + "\n```")
    assert said["status"] == "answered" and said["model"] is None and said["message"].startswith("The reply read 6 compounds.")


def test_each_compound_is_checked_here_and_what_is_not_certain_is_left_for_the_chemist():
    compounds = {item["name"]: item for item in json.loads(REPLY)["compounds"]}
    found = {name: scheme_picture.resolve(item) for name, item in compounds.items()}
    assert found["benzaldehyde"] == {"smiles": "O=Cc1ccccc1", "flagged": False, "said": "Name and structure agree."}
    assert found["Ph3P=CHCO2Me"]["flagged"] and found["Ph3P=CHCO2Me"]["said"].startswith("Read from the name without certainty")
    assert found["DCM"] == {"smiles": "ClCCl", "flagged": False, "said": "Found by its name."}
    assert found["methyl cinnamate"] == {"smiles": "COC(=O)/C=C/c1ccccc1", "flagged": False, "said": "Name and structure agree."}
    assert found["TMB"]["smiles"] == "COc1cc(OC)cc(OC)c1" and not found["TMB"]["flagged"]          # the app's shorthand
    assert found["Xq-7"] == {"smiles": "", "flagged": True, "said": "No structure: the drawing could not be read with "
                                                                     "confidence. Write its SMILES, name or CAS number."}
    assert scheme_picture.resolve(dict(compounds["benzaldehyde"], smiles="C1CC"))["flagged"]          # not a structure RDKit reads
    other = scheme_picture.resolve(dict(compounds["benzaldehyde"], smiles="CC=O"))                      # the name says otherwise
    assert other["flagged"] and "does not match the name" in other["said"]
    assert scheme_picture.resolve(dict(compounds["Xq-7"], smiles="CC(=O)Cl"), mine=True) == {"smiles": "CC(=O)Cl", "flagged": False,
                                                                                           "said": "As you wrote it."}


def test_a_misspelled_name_is_found_by_its_usual_name_and_the_readers_doubt_is_shown():
    """A real notebook page read live (2026-11-30): "benzafibrate" written, hedges put into the name, so no structure was
    found by name; the reply now keeps the words as written, a usual name and a note apart."""
    compound = {"role": "starting material", "name": "benzafibrate", "usual_name": "bezafibrate", "smiles": "", "drawn": False,
                "certain": False, "amount": "108.5 mg", "equivalents": None, "note": "first letters hard to read"}
    found = scheme_picture.resolve(compound)
    assert found["smiles"] == "CC(C)(Oc1ccc(CCNC(=O)c2ccc(Cl)cc2)cc1)C(=O)O" and not found["flagged"]
    assert found["said"] == "Found by its name. The reader notes: first letters hard to read."
    old_form = {key: value for key, value in compound.items() if key not in ("usual_name", "note")}
    reading = scheme_picture._strict({"compounds": [old_form], "conditions": {key: "" for key in scheme_picture.CONDITIONS}})
    assert reading["compounds"][0]["usual_name"] == "" and reading["compounds"][0]["note"] == ""   # a pasted reply of the old form
