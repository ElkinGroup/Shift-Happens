"""The evidence table of a compound: what each technique says, and one sentence that names them."""
from reactionnmr import evidence


def row(**more):
    return {"candidate_id": "x", "eligible": True, **more}


def test_each_technique_says_one_thing_and_the_sentence_leads_with_what_sees_it():
    found = row(distinct={"status": "found", "seen": [{"kind": "HSQC", "position": [5.26, 113.7]}], "near": [], "missing": []},
                patterns={"h": {"kind": "HSQC", "matched": 3, "total": 3}, "c": {"kind": "13C", "matched": 4, "total": 5}},
                mixture_fit={"call": "undetermined", "low": .005, "high": .02})
    table = evidence.build(found, {"x": "X"}, None, {"p": "1H", "c": "13C", "h": "HSQC"},
                           lcms_entry={"seen": [{"mass": True, "retention_time_min": 3.6, "together": 5}]})
    says = {item["technique"]: item["says"] for item in table["by"]}
    assert says == {"HSQC": "supports", "LC-MS": "supports", "¹³C": "consistent", "¹H": "consistent"}
    assert table["sentence"].startswith("Seen by HSQC (its own signal at 5.26 / 113.7 ppm); Seen by LC-MS (its mass at 3.60 min, 5 ions agree)")
    assert "¹H consistent (at 0–2 % of the fitted mixture)" in table["sentence"]


def test_a_spectrum_too_weak_for_it_is_silent_and_says_its_reach_and_one_with_nothing_predicted_says_nothing():
    weak = row(distinct={"status": "not_found", "seen": [], "near": [], "missing": []},
               patterns={"h": {"kind": "HSQC", "matched": 0, "total": 4}}, mixture_fit={"call": "absent", "low": 0., "high": .03})
    reach = {"least_fraction": .11, "sentence": "This HSQC would show a compound only above about 11 % of mesitylene (per H)."}
    table = evidence.build(weak, {"x": "X"}, None, {"p": "1H", "h": "HSQC", "y": "COSY"}, lcms_entry={}, reaches={"h": reach})
    lines = {item["technique"]: (item["says"], item["detail"]) for item in table["by"]}
    assert lines["HSQC"][0] == "silent" and "this HSQC would show a compound only above about 11 % of mesitylene" in lines["HSQC"][1]
    assert lines["¹H"] == ("silent", "under 5 % of the fitted mixture, too little for the ¹H fit to judge")
    assert lines["LC-MS"][0] == "silent" and "COSY" not in lines   # no COSY signal predicted for it


def test_a_missing_own_signal_and_a_ruled_out_fluorine_are_against():
    gone = row(distinct={"status": "not_found", "seen": [], "near": [], "missing": [{"kind": "13C", "position": [121.6]}]},
               patterns={"c": {"kind": "13C", "matched": 1, "total": 6}},
               fluorine={"status": "ruled_out", "text": "No ¹⁹F signal between -60 and -66 ppm, where a CF3 lies. More."})
    table = evidence.build(gone, {"x": "X"}, None, {"c": "13C", "f": "19F"})
    assert {item["technique"]: item["says"] for item in table["by"]} == {"¹³C": "against", "¹⁹F": "against"}
    assert table["verdict"] == "Not found" and "¹⁹F against (No ¹⁹F signal between -60 and -66 ppm, where a CF3 lies)" in table["sentence"]


def test_a_signal_the_rule_matched_but_shares_with_others_is_consistent_not_seen():
    shared = row(distinct={"status": "indistinguishable", "seen": [{"kind": "HSQC", "position": [7.80, 132.95]}], "near": [], "missing": [],
                           "shares_with": ["b", "c"], "shares_with_names": ["phenylboronic acid", "benzonitrile"]},
                 patterns={"h": {"kind": "HSQC", "matched": 1, "total": 1}})
    line = evidence.build(shared, {"x": "X"}, None, {"h": "HSQC"})["by"][0]
    assert line["says"] == "consistent" and line["detail"] == "its signal at 7.80 / 132.9 ppm is also predicted for phenylboronic acid, benzonitrile"


def test_an_alternative_is_one_line_naming_what_it_shares_and_what_is_its_own():
    item = {"id": "a", "name": "triflyl enamine", "smiles": "C", "from": "consultation", "shares": ["1H 6.44", "HSQC 6.44/117.90"],
            "own": {"lcms": "m/z 260.1 [M+H]+ at 3.14 min", "mass": 259.0854}}
    assert evidence.alternative_line(item) == ("An alternative that shares its signals: triflyl enamine (shares 1H 6.44, HSQC 6.44/117.90); "
                                               "its own: m/z 260.1 [M+H]+ at 3.14 min, M 259.09.")
    assert evidence.alternative_line(dict(item, own={"lcms": "", "mass": None}, shares=[])).endswith(
        "triflyl enamine; its own: no LC-MS peak of its own.")


def test_an_entry_without_stereo_marks_beside_one_that_specifies_them_is_one_compound():
    from reactionnmr.evidence import ORIGIN_RANK, ranks, stereo_duplicates

    listed = [{"id": "plain", "smiles": "CC(C)N(C=CC(=O)c1ccccc1)C(C)C", "source": "Reaction checklist · Possible product of the conditions"},
              {"id": "E", "smiles": "CC(C)N(/C=C/C(=O)c1ccccc1)C(C)C", "origin": "suggested by the consultation"},
              {"id": "geraniol", "smiles": "CC(C)=CCC/C(C)=C/CO"}, {"id": "nerol", "smiles": r"CC(C)=CCC/C(C)=C\CO"},
              {"id": "ring", "smiles": "c1ccc(C2CCC2c2ccccc2)cc1"}, {"id": "cis", "smiles": "c1ccc([C@H]2CC[C@@H]2c2ccccc2)cc1"}]
    kept = {record["id"]: record for record in stereo_duplicates(listed)}
    assert kept["plain"]["included"] is False and kept["plain"]["duplicate_of"] == "E"   # the checklist's and the reply's enaminone
    assert ranks([kept["E"]])["E"] == ORIGIN_RANK["rules"]   # it ranks as the better-established entry
    assert kept["geraniol"].get("included", True) and kept["nerol"].get("included", True)   # both specified: two compounds
    assert kept["ring"]["included"] is False   # one specified isomer: the unmarked entry is that compound
    with_trans = stereo_duplicates(listed[4:] + [{"id": "trans", "smiles": "c1ccc([C@H]2CC[C@H]2c2ccccc2)cc1"}])
    assert [record["id"] for record in with_trans if record.get("included", True) is False] == ["ring"]   # cis and trans: all it leaves open
    assert stereo_duplicates(listed[4:5] + [{"id": "a", "smiles": "C[C@H](O)CC"}])[0].get("included", True)   # nothing marked beside it
    enantiomers = stereo_duplicates([{"id": "trans", "smiles": "c1ccc([C@@H]2CC[C@H]2c2ccccc2)cc1"},
                                     {"id": "isomer 2", "smiles": "c1ccc([C@H]2CC[C@@H]2c2ccccc2)cc1"},
                                     {"id": "cis", "smiles": "c1ccc([C@H]2CC[C@H]2c2ccccc2)cc1"}])
    assert [(record["id"], record.get("duplicate_of")) for record in enantiomers if record.get("included", True) is False] == [
        ("isomer 2", "trans")]   # the two drawn trans enantiomers are one compound; cis (meso) stays apart
