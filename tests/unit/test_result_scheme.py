"""The result drawing: where each compound goes, that its words are the compound list's, and that both file formats hold it."""
import pytest
from rdkit import Chem

from reactionnmr import result_scheme

AMIDE, NITROSO, ACID, STANDARD = "CC(=O)Nc1ccccc1", "CC(=O)N(N=O)c1ccccc1", "CC(=O)O", "FC(F)(F)c1cc(Br)cc(Br)c1"
CANDIDATES = [{"id": name, "name": name, "smiles": smiles} for name, smiles in
              (("amide", AMIDE), ("nitroso", NITROSO), ("acid", ACID), ("standard", STANDARD))]


def row(identifier, status, matched=3, **more):
    position = {"kind": "HSQC", "position": [7.08, 129.5]}
    absent = status == "not_found"   # excluded: nothing of it seen, its signal missing from an HSQC that shows 3 %
    return {"candidate_id": identifier, "eligible": True, "pattern": {"kind": "HSQC", "matched": matched, "total": 3},
            "distinct": {"status": status, "seen": [] if absent else [position], "near": [] if absent else [position], "missing": [position],
                         "shares_with_names": ["amide"],
                         **({"floor": {"kind": "HSQC", "least_fraction": .03, "against": "amide",
                                       "sentence": "This HSQC would show a compound only above about 3 % of amide (per H)."}} if absent else {})},
            **more}


def measured(amount):
    return {"amount": amount, "low": amount - .02, "high": amount + .02, "flagged": False}


SCREEN = {"results": [row("amide", "found"), row("nitroso", "unclear"), row("acid", "not_found"), row("standard", "found")]}
AMOUNTS = {"standard_id": "standard", "names": {"standard": "the dibromide"}, "tubes": [
    {"start": True, "measured": {"standard": "standard", "rows": [dict(measured(1.), id="amide")]}},
    {"start": False, "quantitative": None, "unassigned": [{"range_ppm": [6., 10.5], "unassigned_hydrogens": 2.4}],
     "measured": {"standard": "standard", "rows": [dict(measured(.33), id="amide"), dict(measured(.14), id="nitroso")]}}]}
REACTION = {"reactants": [AMIDE, STANDARD], "products": [NITROSO], "conditions": "NOBF4, pyridine; MeCN, 0 °C, 30 min"}


def test_the_intended_product_stays_in_the_drawing_and_says_why_it_has_no_ratio():
    screen = {"results": [row("amide", "found"), row("nitroso", "not_found"), row("acid", "not_found")]}
    scheme = result_scheme.build(REACTION, CANDIDATES[:3], screen, AMOUNTS)
    product = scheme["right"][-1]   # drawn although not found, after what was found
    assert (product["name"], product["word"], product["intended"]) == ("nitroso", "Not found", True)
    assert [item["name"] for item in scheme["right"]] == ["amide", "nitroso"]
    assert product["caption"] == ["nitroso", "Not found", "ratio 0.14 (0.12–0.16)"]   # a ratio that was measured is shown
    amounts = {"tubes": [{"start": False, "quantitative": None, "measured": {"standard": None, "rows": [dict(measured(1.), id="amide")]}}]}
    product = result_scheme.build(REACTION, CANDIDATES[:3], screen, amounts)["right"][-1]
    assert product["caption"] == ["nitroso", "Not found", "no ratio: the spectra do not show it"]
    assert [item["name"] for item in result_scheme.build(REACTION, CANDIDATES[:3], screen, amounts)["more"]] == ["acid"]


def many(count):
    candidates = [{"id": f"c{index}", "name": f"compound {index}", "smiles": "C" * (index + 2) + "O"} for index in range(count)]
    return candidates, {"results": [row(item["id"], "found") for item in candidates]}


def captions(document):
    """The text under each structure of a CDXML document, by its first line (the name)."""
    import xml.etree.ElementTree as ET
    texts = ["".join(part.text or "" for part in item.iter("s")) for item in ET.fromstring(document.split("\n", 2)[2]).iter("t")]
    return {text.split("\n")[0]: text.split("\n")[1:] for text in texts if "\n" in text}


def test_the_chemdraw_file_holds_the_structures():
    scheme = result_scheme.build(REACTION, CANDIDATES, SCREEN, AMOUNTS)
    document = result_scheme.cdxml(scheme)
    back = sorted(Chem.MolToSmiles(mol) for mol in Chem.MolsFromCDXML(document))
    assert back == sorted(Chem.MolToSmiles(Chem.MolFromSmiles(smiles)) for smiles in (AMIDE, STANDARD, NITROSO, AMIDE, STANDARD))
    assert "ratio 0.33 (0.31-0.35)" in document and "NOBF4, pyridine, MeCN" in document and "0 °C" in document
    assert "Test reaction" not in document and "Ratios:" not in document and "belongs to no listed compound" not in document   # the scheme alone
    assert 'InterpretChemically="no"' in document
    with pytest.raises(ValueError):
        result_scheme.cdxml(dict(scheme, left=[], right=[]))


def test_the_chemdraw_file_captions_each_ticked_compound_with_its_word_and_amount_and_leaves_out_the_others():
    scheme = result_scheme.build(REACTION, CANDIDATES, SCREEN, AMOUNTS, drawn={"nitroso", "acid"})
    document = result_scheme.cdxml(scheme)
    said = captions(document)
    assert said["nitroso"] == ["Possibly", "ratio 0.14 (0.12-0.16)"]
    assert said["acid"] == ["Not found", "no ratio: the spectra do", "not show it"]   # a missing amount says why
    assert said["amide"] == ["ratio 1.00 (0.98-1.02)", "at the start"]   # a reactant: its name and start ratio
    assert "amide (unreacted)" not in said and len(Chem.MolsFromCDXML(document)) == 4   # unticked: not after the arrow
    reactants_only = result_scheme.cdxml(dict(scheme, right=[]))   # nothing ticked: the reactants and the arrow
    assert len(Chem.MolsFromCDXML(reactants_only)) == 2 and "<arrow" in reactants_only
    unanalyzed = captions(result_scheme.cdxml(result_scheme.build(REACTION, CANDIDATES, None, None, drawn={"nitroso"})))
    assert unanalyzed["nitroso"] == ["Not analyzed yet", "no ratio: amounts not", "measured"]


def test_more_compounds_than_one_row_holds_are_all_drawn():
    candidates, screen = many(11)
    scheme = result_scheme.build({}, candidates, screen, None)
    assert len(scheme["right"]) == 11
    assert len(Chem.MolsFromCDXML(result_scheme.cdxml(scheme))) == 11   # the ChemDraw file takes them all, four to a row


def test_conditions_typed_with_the_word_degrees_are_drawn_with_the_sign():
    scheme = result_scheme.build({"conditions": "Water; 80 degrees C; 1 hour"}, CANDIDATES, None, None)
    assert scheme["conditions"] == ["Water, 80 °C", "1 hour"]


def test_long_chemical_names_wrap_at_spaces_and_punctuation_never_mid_word():
    assert result_scheme._wrap("cyclobutanecarboxylic acid", 24) == ["cyclobutanecarboxylic", "acid"]
    assert result_scheme._wrap("tetrahydrofuran", 12) == ["tetrahydrofuran"]
    assert result_scheme._wrap("triphenylphosphine oxide", 16) == ["triphenylphosphine", "oxide"]
    wrapped = result_scheme._wrap("2-methyl-3-(4-nitrophenyl)propanal", 18)
    assert "".join(wrapped) == "2-methyl-3-(4-nitrophenyl)propanal"
    assert all(line.endswith(("-", ")", ",")) or line == wrapped[-1] for line in wrapped)
