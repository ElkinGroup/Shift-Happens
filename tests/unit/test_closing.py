"""The app's checks of a submitted report (``closing``) and the completeness check under them (``analysis_helper``'s
unused regions), on a made-up 600 MHz 1H spectrum: a huge standard singlet with a small singlet on its flank, a
doublet beside another line, and a line the app owns. No model call."""
import json
from types import SimpleNamespace

import numpy as np
import pytest

from reactionnmr import analysis_helper, closing, consult_tools, workspace

MHZ, WIDTH = 600., .001   # field; half width at half height of every line, ppm (0.6 Hz)
LINES = {   # id: (ppm, height over the noise, the app's owner)
    "M22": [(1.3145, 6000., None)],             # a tert-butyl ether singlet on the flank of the standard's line
    "M23": [(1.3309, None, None)],              # the flank entry of the standard's line ("br"), whose range holds M22's top
    "M26": [(1.3713, 300000., None)],           # the standard's tert-butyl singlet
    "M40": [(2.0450, 20000., "known")],         # a singlet the app owns, with a dip on its wing (below)
    "M131": [(7.5350, 20000., None)],           # the standard's doublet, J 8.4 Hz, split by the table over two entries
    "M132": [(7.5490, 20000., None), (7.5580, 3000., None)]}   # its second line, and another compound's line 0.016 ppm from the doublet's center
RANGES = {"M22": (1.3062, 1.3234), "M23": (1.3127, 1.3491), "M26": (1.3691, 1.3736), "M40": (2.0425, 2.047), "M131": (7.5288, 7.5407),
          "M132": (7.5434, 7.565)}
STANDARD = {"name": "4,4'-di-tert-butylbiphenyl", "smiles": "CC(C)(C)c1ccc(-c2ccc(C(C)(C)C)cc2)cc1", "role": "solvent, standard or contaminant",
            "confidence": "certain", "rests_on": ["own_1h_multiplets", "hsqc"], "amount": "1", "amount_basis": "the unit",
            "signals": ["M23", "M26"],
            "assignments": [{"atoms": "C(CH3)3", "nucleus": "1H", "shift": "1.371 s, 18 H"},
                            {"atoms": "H-3/H-5", "nucleus": "1H", "shift": "7.542 d, 8.4 Hz, 4 H"},
                            {"atoms": "CH3", "nucleus": "13C", "shift": "31.4"}, {"atoms": "C(CH3)3", "nucleus": "13C", "shift": "34.6"}]}


def lorentzian(x, ppm, height):
    return height * WIDTH ** 2 / ((x - ppm) ** 2 + WIDTH ** 2)


@pytest.fixture
def folder(tmp_path):
    """The made-up workspace: spectra.json, signals.json, ch_table.json, the 1H arrays and the app shim."""
    x = np.arange(.5, 8., .0002)
    y = np.random.default_rng(7).normal(0., 1., len(x))
    for lines in LINES.values():
        y += sum(lorentzian(x, ppm, height) for ppm, height, _ in lines if height)
    dip = (x > 2.0745) & (x < 2.0757)   # a shallow valley on the owned line's wing: what stands beyond it is that line's slope
    y[dip] -= 2.
    np.save(tmp_path / "S1.x.npy", x)
    np.save(tmp_path / "S1.npy", y)
    items = []
    for key, lines in LINES.items():
        made = [{"ppm": ppm, "height": height or float(np.interp(ppm, x, y)), "owner": {"kind": owner, "name": "Ethyl acetate"} if owner else None}
                for ppm, height, owner in lines]
        items.append({"id": key, "ppm": lines[0][0], "range_ppm": list(RANGES[key]), "multiplicity": "s", "lines": made,
                      "snr": max(line["height"] for line in made), "needs_owner": not lines[0][2], **({"flank_of": "M26"} if key == "M23" else {})})
    (tmp_path / "spectra.json").write_text(json.dumps({"spectra": [{"label": "S1", "kind": "1H", "isotopes": ["1H"], "timepoint": "T1", "role": "reaction",
                                                                    "frequency_mhz": MHZ, "noise": 1.}]}), encoding="utf-8")
    (tmp_path / "signals.json").write_text(json.dumps({"spectra": [{"label": "S1", "kind": "1H", "timepoint": "T1", "analyzed": True, "items": items}]}),
                                           encoding="utf-8")
    (tmp_path / "ch_table.json").write_text(json.dumps({"rows": [{"h": 1.3048, "c": 28.42, "signal": "M22", "residue": None},
                                                                 {"h": 1.3713, "c": 31.47, "signal": "M26", "residue": None}]}), encoding="utf-8")
    (tmp_path / "app.py").write_text(workspace.SHIM, encoding="utf-8")
    yield tmp_path
    consult_tools.stop_code(tmp_path)


def at(regions, ppm, reach=.003):
    return [region for region in regions if region["low"] - reach <= ppm <= region["high"] + reach]


def test_a_line_on_the_flank_of_a_held_line_is_found_and_a_slope_is_no_region(folder):
    """A named entry takes its own lines, not a neighbor entry's line inside its range; a line in
    the taken points is found by subtracting the held lines' fitted Lorentzians; a stretch whose top is the slope of a
    held line is no region; a shift alone takes the nearest table entry within 0.01 ppm and its written multiplet's
    width, not 0.02 ppm either side."""
    regions, made = analysis_helper._unused(folder, {"compounds": [STANDARD]})
    singlet, = at(regions, 1.3145)
    assert singlet["low"] <= 1.3145 <= singlet["high"] and singlet["height_snr"] > 1000 and "M22" in singlet["ids"]
    beside, = at(regions, 7.558)   # 0.016 ppm from the doublet's center: hidden by a fixed 0.02 ppm
    assert "M132" in beside["ids"] and not at(regions, 7.535, 0) and not at(regions, 7.549, 0)   # the doublet itself is held
    assert not at(regions, 1.3713, .002) and not at(regions, 2.045, .002)
    assert not [region for region in regions if 2.047 < region["ppm"] < 2.08] and made["flanks"] >= 1   # the owned line's slope
    # the same singlet named by the report: taken
    regions, _ = analysis_helper._unused(folder, {"compounds": [dict(STANDARD, signals=["M22", "M23", "M26"])]})
    assert not at(regions, 1.3145, 0)
    # an owner the report names by id or by shift takes it too (plan 2.4: a satellite, artifact or solvent line)
    for owners in ({"M22": "artifact"}, {"1.3145": "artifact"}):
        regions, _ = analysis_helper._unused(folder, {"compounds": [STANDARD], "owners": owners})
        assert not at(regions, 1.3145, 0), owners


@pytest.mark.parametrize("text, hz", [("7.542 d, 8.4 Hz, 4 H", 5.2), ("4.12 q, J 7.1, 2 H", 11.65), ("6.32 br dd, 9.1/4.3 Hz, 1 H", 7.7),
                                      ("1.371 s, 18 H", 1.), ("7.565 m, 2 H", 3.), ("8.75 br s, 1 H", 3.), ("3.83 dd, 1 H", 3.)])
def test_a_written_multiplet_gives_its_own_width(text, hz):
    assert analysis_helper._half_width_hz(text) == pytest.approx(hz)


ASSIGNED = """{name} against T1: S1 1H (40 peaks)
Predicted shifts order the candidates (within 0.6 ppm 1H, 6 ppm 13C) and decide nothing: a position is assigned by the HSQC, HMBC and COSY peaks that fit its bonds.
C1 CH3 x6 (bonded to C2): predicted 13C 31.0, 1H 1.35
    HSQC 1.371 / 31.5 [M26]: HMBC C2 (1/1)
    HSQC 1.305 / 28.4 [M22]: HMBC none (0/1)
C2 C x2 (bonded to C1, C3): predicted 13C 34.0
    34.6 (13C): HMBC from C1 (1/1)
C5 CH x4 (bonded to C4, C6): predicted 13C 126.0, 1H 7.50: no HSQC cross-peak near both"""


def test_the_checks_flag_what_the_report_leaves_open(folder, monkeypatch):
    """Assign on every structure, the maps at the signals of what is held possible, the flags,
    and the unused regions by size; the items that hold the run are marked."""
    monkeypatch.setattr(consult_tools, "assign", lambda store, data, smiles, brief=False: ASSIGNED.format(name=smiles))
    ether = {"name": "tert-Butyl ether", "smiles": "CCOC(C)(C)C", "role": "side product", "confidence": "possible", "rests_on": [],
             "amount": "", "amount_basis": "", "signals": ["M132"], "assignments": [{"atoms": "CH3", "nucleus": "1H", "shift": "7.558 s, 9 H"}]}
    # the standard given the ether's singlet as its own 9 H: its carbon is 28.4, and its area is not 9 H of the standard
    named = dict(STANDARD, signals=["M22", "M23", "M26"], assignments=STANDARD["assignments"] + [
        {"atoms": "C(CH3)3, second", "nucleus": "1H", "shift": "1.3145 s, 9 H"}])
    other = dict(STANDARD, name="Biphenyl twin", smiles="c1ccc(-c2ccccc2)cc1", rests_on=[], signals=["M131"], assignments=[
        {"atoms": "H-2", "nucleus": "1H", "shift": "7.535 s, 2 H"}])
    report = {"compounds": [named, other, ether], "unit": named["name"]}
    digest, items = closing.checks(folder, report, None, data={})
    kinds = {item["id"]: item for item in items}
    hsqc = kinds["hsqc 1.30/28.4"]
    assert hsqc["kind"] == "hsqc" and closing.required(hsqc) and "3.0 ppm from every carbon they assign" in hsqc["text"]
    assert "hsqc 1.37/31.5" not in kinds   # the standard's own carbon
    assert closing.required(kinds["shared M131"]) and "none says it is shared" in kinds["shared M131"]["text"]
    assert kinds["spread 4,4'-di-tert-butylbiphenyl"]["size"] is None and not closing.required(kinds["spread 4,4'-di-tert-butylbiphenyl"])
    assert kinds["word Biphenyl twin"]["kind"] == "word" and not closing.required(kinds["word Biphenyl twin"])
    assert all(item["kind"] == "unused" and item["share"] is not None for item in items if item["id"].startswith("unused"))
    lines = digest.splitlines()
    assert lines[0] == "The app's checks of report.json:" and "1. assign on each structure:" in lines
    assert any(line.startswith("  4,4'-di-tert-butylbiphenyl: nothing measured near C5 CH x4 (13C 126.0, 1H 7.50 predicted)") for line in lines)
    assert any("HSQC 1.371 / 31.5 [M26] is the nearest cross-peak of" in line for line in lines)   # two structures on one cross-peak
    assert "2. The maps and other tubes at the signals of the compounds held possible and of the unknowns:" in lines
    assert any(line.strip().startswith("M132 7.549") for line in lines)   # app.open_pass, run in the workspace's Python
    assert "* [hsqc 1.30/28.4] " + hsqc["text"] in lines and "  [word Biphenyl twin] " + kinds["word Biphenyl twin"]["text"] in lines
    assert lines[-1].startswith("Answer every item marked * (50x the noise or 2 % of the free 1H area)")
    # a cross-peak given an owner in owners, by the flag's id or as map_table prints it, is no flag
    for key in ("hsqc 1.30/28.4", "1.305 | 28.4"):
        _, owned = closing.checks(folder, dict(report, owners={key: "artifact"}), None, data={})
        assert "hsqc 1.30/28.4" not in {item["id"] for item in owned}, key
    # a compound's flags are said once
    _, again = closing.checks(folder, report, None, data={}, said={"word Biphenyl twin", "hsqc 1.30/28.4"})
    assert "word Biphenyl twin" not in {item["id"] for item in again} and "hsqc 1.30/28.4" in {item["id"] for item in again}


def test_an_item_is_answered_when_the_new_checks_no_longer_hold_it():
    region = {"id": "unused 1.315", "kind": "unused", "ppm": [1.304, 1.323], "size": 6000., "share": .001}
    small = {"id": "unused 0.900", "kind": "unused", "ppm": [.88, .92], "size": 12., "share": .019}
    flag = {"id": "shared M131", "kind": "shared", "ppm": [7.53, 7.54], "size": 20000.}
    word = {"id": "word X", "kind": "word", "ppm": None, "size": None}
    assert [closing.required(item) for item in (region, small, flag, word)] == [True, False, True, False]
    assert closing.answered([region, flag, small, word], [dict(region, id="unused 1.316", ppm=[1.305, 1.323])]) == [flag]
    assert closing.answered([region, flag], [region, flag]) == []


def test_worker_entries_merge_into_one_report_with_what_could_not_be_taken(folder):
    """Plan B5: the parallel Analysis's entries, each read by the report's own reader."""
    def stored(kind):
        return [{"name": "Water", "smiles": "O", "source": "Knowns · water", "known_word": {"state": "found"}},
                {"name": "Listed product", "smiles": "CCO", "source": "scheme"}] if kind == "candidate" else []
    unknown = {"name": "Unknown A", "fragment": "a tert-butyl ether, 1.31 s 9 H, HSQC 28.4", "signals": ["M22"], "amount": "0.05",
               "amount_basis": "M22 as 9 H", "tried": "assign on tert-butanol: no OH"}
    entries = [{"kind": "compound", "entry": STANDARD, "conflicts": [], "incomplete": False},
               {"kind": "compound", "entry": dict(STANDARD, name="Twin"), "conflicts": [], "incomplete": False},
               {"kind": "compound", "entry": dict(STANDARD, name="Odd", smiles="CCO", role="a catalyst"), "conflicts": [], "incomplete": False},
               {"kind": "unknown", "entry": unknown, "conflicts": [], "incomplete": True}]
    report = closing.merge(entries, {"unit": STANDARD["name"], "offsets": "1H 0.00", "unit_integral": "", "established": ""}, SimpleNamespace(list=stored))
    assert [item["name"] for item in report["compounds"]] == [STANDARD["name"]] and report["unit"] == STANDARD["name"]
    assert [item["name"] for item in report["unknowns"]] == ["Unknown A"] and report["unknowns"][0]["signals"] == ["M22"]
    assert [item["why"].split(":")[0] for item in report["unmerged"]] == ["the same structure as 4,4'-di-tert-butylbiphenyl, which the report holds", "Odd"]
    assert report["app_rows"] == [{"name": "Water", "smiles": "O"}] and report["axis_note"] == "1H 0.00"


def test_the_draft_mass_balance_sums_each_starting_materials_units_in_the_entries_amounts():
    """Each starting material's units in the report's compounds and sets with an amount (a compound that holds two
    counts twice; the unit, solvents and contaminants left out), over the ranges given, as a share of the loading where
    the conditions give it and the standard's amount; the unknowns apart; "" with nothing to count."""
    aniline, amide, azo = "Nc1ccc(Br)cc1", "CC(=O)Nc1ccc(Br)cc1", "Brc1ccc(/N=N/c2ccc(Br)cc2)cc1"
    reaction = {"reactants": [aniline], "conditions": "0.2 mmol of each substrate; mesitylene (0.1 mmol) internal standard"}

    def stored(reaction):
        return SimpleNamespace(list=lambda kind: [reaction] if kind == "reaction" else [{"name": "4-bromoaniline", "smiles": aniline}] if kind == "candidate" else [])
    medium = "solvent, standard or contaminant"
    report = {"unit": "Mesitylene", "compounds": [
        {"name": "Mesitylene", "smiles": "Cc1cc(C)cc(C)c1", "role": medium, "confidence": "certain", "amount": "1"},
        {"name": "4-bromoaniline (left over)", "smiles": aniline, "role": "starting material left", "confidence": "certain", "amount": "0.30 to 0.40"},
        {"name": "Acetanilide (the product of the acylation)", "smiles": amide, "role": "intended product", "confidence": "probable", "amount": "0.5"},
        {"name": "Bromoaniline in the solvent", "smiles": aniline + ".C", "role": medium, "confidence": "certain", "amount": "3"},
        {"name": "Trace amide", "smiles": amide, "role": "side product", "confidence": "possible", "amount": ""}],
        "sets": [{"name": "Azo isomers", "members": [{"name": "E", "smiles": azo}, {"name": "Z", "smiles": azo.replace("/N=N/", "/N=N\\")}],
                  "confidence": "possible", "amount": "0.05"}],
        "unknowns": [{"name": "Unknown A", "amount": "0.02"}, {"name": "Unknown B", "amount": ""}]}
    text = closing.balance_draft(report, stored(reaction))
    assert text == ("App draft from the merged entries' amounts, mol per mol of Mesitylene: 4-bromoaniline units: 4-bromoaniline (0.3-0.4) "
                    "+ Acetanilide (0.5) + 2 x Azo isomers (0.05) = 0.9-1, 45-50 % of the 0.2 mmol charged. Not counted, no structure: "
                    "Unknown A (0.02). What is missing and where it went: not drafted.")
    unstated = closing.balance_draft(report, stored(dict(reaction, conditions="")))
    assert "= 0.9-1. Not counted" in unstated   # no loading: no share of it
    assert closing.balance_draft(report, stored(dict(reaction, reactants=[]))) == ""
    assert closing.balance_draft(dict(report, compounds=[], sets=[]), stored(reaction)) == ""


def test_a_signal_on_a_flank_named_by_an_unknown_claims_the_region_its_lines_stand_in(folder):
    """An entry that names a flank entry by id claims the region its own lines stand in, whatever the kind of entry
    (an unknown's signals stayed open in a live run until it re-assigned them by shift); a region nothing claims says
    why; an owners key may be a checks item's id as printed."""
    table = json.loads((folder / "signals.json").read_text(encoding="utf-8"))
    for item in table["spectra"][0]["items"]:
        if item["id"] == "M22":
            item["flank_of"] = "M26"
    (folder / "signals.json").write_text(json.dumps(table), encoding="utf-8")
    regions, _ = analysis_helper._unused(folder, {"compounds": [STANDARD]})
    singlet, = at(regions, 1.3145)
    assert analysis_helper._why(singlet) == "no entry names M22 (M23 is named by 4,4'-di-tert-butylbiphenyl)"
    unknown = {"name": "Unknown A", "fragment": "a tert-butyl group, 1.31 s", "signals": ["M22"]}
    for report in ({"compounds": [STANDARD], "unknowns": [unknown]}, {"compounds": [STANDARD], "owners": {"unused 1.315": "artifact"}}):
        regions, _ = analysis_helper._unused(folder, report)
        assert not at(regions, 1.3145, 0), report


def test_line_fit_areas_are_in_the_units_of_integrals(folder, monkeypatch):
    """A resolved line's fitted area and its window's integral agree (runs rescaled areas given in noise x Hz)."""
    monkeypatch.setattr(analysis_helper, "FOLDER", folder)
    fitted = analysis_helper.fit_at("S1", 7.5, 7.6, [7.535, 7.549, 7.558])["lines"]
    integral = analysis_helper.integrate("S1", [(7.525, 7.545)])[0]["area"]
    assert fitted[-1]["ppm"] == pytest.approx(7.535, abs=.001) and fitted[-1]["area"] == pytest.approx(integral, rel=.1)


def test_the_maps_part_prints_the_largest_columns_and_counts_the_rest(monkeypatch):
    asked = []
    monkeypatch.setattr(consult_tools, "run_code", lambda folder, code: asked.append(code) or "M1 1.000")
    items = {f"M{number}": {"id": f"M{number}", "ppm": number / 10, "range_ppm": [number / 10 - .01, number / 10 + .01], "snr": number}
             for number in range(1, 21)}
    unknown = {"name": "Unknown A", "fragment": "many lines", "signals": list(items)}
    lines = closing._maps(".", {"unknowns": [unknown]}, items)
    wanted = eval(asked[0].split("open_pass(")[1].split(", most")[0])   # noqa: S307 - the list the code was given
    assert wanted == [f"M{number}" for number in range(20, 20 - closing.MOST_COLUMNS, -1)]
    assert lines[-1] == "  and 5 smaller signals: app.open_pass([...]) gives theirs"


def test_a_shift_written_after_a_note_is_read_and_assignments_that_are_no_objects_are_skipped():
    items = {"M5": {"id": "M5", "ppm": 2.640, "range_ppm": [2.63, 2.65]}}
    entry = {"assignments": [{"nucleus": "1H", "shift": "m (centre 2.640), 2 H"}, "a note", {"nucleus": "1H", "shift": "~4.15"}]}
    ids, windows = analysis_helper._claimed(entry, items, 600.)
    assert ids == {"M5"} and len(windows) == 2 and windows[1][0] < 4.15 < windows[1][1]
    assert analysis_helper._named(entry) == set() and analysis_helper._spans(entry, "1H", .02)[1] == pytest.approx((4.13, 4.17))


def test_compile_report_reads_cosy_partners_written_as_row_ids(folder, monkeypatch):
    """The C-H table names a COSY partner by its row ("H2"); read as a number it raised inside compile_report's step
    that fills in the evidence a compound's own assignments show, which then stopped for that compound and every later one."""
    (folder / "ch_table.json").write_text(json.dumps({"rows": [
        {"id": "H1", "h": 1.3713, "c": 31.47, "signal": "M26", "cosy": ["H2", "M40 2.05 (no carbon)"], "hmbc": []},
        {"id": "H2", "h": 7.5420, "c": 127.0, "signal": "M131", "cosy": ["H1"], "hmbc": []}]}), encoding="utf-8")
    monkeypatch.setattr(analysis_helper, "FOLDER", folder)
    analysis_helper._json.cache_clear()   # the files are read once per workspace's Python
    analysis_helper.compile_report([dict(STANDARD, rests_on=["own_1h_multiplets"])], unit=STANDARD["name"], sample="T1")
    analysis_helper._json.cache_clear()
    written, = json.loads((folder / "report.json").read_text(encoding="utf-8"))["compounds"]
    assert {"hsqc", "hmbc_or_cosy"} <= set(written["rests_on"])
