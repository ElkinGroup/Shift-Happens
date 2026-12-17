"""The assignment record on the tarragon example: DMC-2, COc1ccc(CCC(=O)c2ccc(O)cc2O)cc1, in a ¹H spectrum."""
import pytest

from reactionnmr import assignments
from reactionnmr.example import unpack_example
from reactionnmr.store import Store


@pytest.fixture
def store(tmp_path):
    with Store(unpack_example(tmp_path / "example.rnmr", "tarragon")) as value:
        yield value


@pytest.fixture
def ether(store):
    return next(c["id"] for c in store.list("candidate") if c["name"].startswith("DMC-2"))


@pytest.fixture
def proton(store):
    return store.list("experiment")[0]["id"]


def test_a_chemists_assignment_is_stored_and_takes_the_place_of_the_apps_for_those_atoms(store, ether, proton):
    saved = assignments.assign(store, proton, {"ppm": 3.80, "ppm2": None}, ether, [0])
    assert saved["by"] == "chemist" and saved["atom_ids"] == [0] and saved["peak"] == {"ppm": pytest.approx(3.80), "ppm2": None}
    found = assignments.listing(store, experiment_id=proton, candidate_id=ether)
    assert [a["by"] for a in found if a["atom_ids"] == [0]] == ["chemist"]
    assert any(a["by"] == "app" for a in found)   # its other atoms keep the app's matches
    assert assignments.listing(store, experiment_id="another spectrum") == []


def test_assigning_the_same_atoms_again_moves_the_assignment(store, ether, proton):
    first = assignments.assign(store, proton, {"ppm": 3.80}, ether, ["atom-0"])
    second = assignments.assign(store, proton, {"ppm": 3.76}, ether, ["atom-0:generated-H-12"])
    assert second["id"] == first["id"] and len(store.list(assignments.KIND)) == 1
    assert assignments.listing(store, screen={})[0]["peak"]["ppm"] == pytest.approx(3.76)


def test_a_region_is_kept_with_its_edges(store, ether, proton):
    saved = assignments.assign(store, proton, {"ppm": 7.2, "ppm2": None, "range": [7.3, 7.1]}, ether, [4, 18])
    assert saved["peak"]["range"] == [pytest.approx(7.1), pytest.approx(7.3)]
    assert assignments.peak_text(saved) == "7.10–7.30 ppm (¹H)"


@pytest.mark.parametrize("peak, atoms, by, message", [
    ({"ppm": 3.8}, [2], "chemist", "C3 cannot give a signal in a ¹H spectrum"),   # the ring carbon that carries the methoxy has no hydrogen
    ({"ppm": 3.8}, [], "chemist", "Pick the atoms"),
    ({"ppm": 3.8}, [40], "chemist", "not part of this structure"),
    ({"ppm": 25.0}, [0], "chemist", "outside the ¹H range"),
    ({"ppm": None}, [0], "chemist", "Pick a peak"),
    ({"ppm": 3.8}, [0], "app", "not stored"),
])
def test_what_cannot_be_assigned_is_refused_with_the_reason(store, ether, proton, peak, atoms, by, message):
    with pytest.raises(ValueError, match=message):
        assignments.assign(store, proton, peak, ether, atoms, by=by)
    assert store.list(assignments.KIND) == []


def test_a_chromatogram_peak_takes_the_whole_compound(store, ether):
    saved = assignments.assign(store, "lc-run-1", {"minutes": 4.31, "mz": 273.1}, ether, [])
    assert saved["atom_ids"] == [] and assignments.peak_text(saved) == "4.31 min, m/z 273.1"
    assert assignments.listing(store, experiment_id="lc-run-1", screen={}) == [saved]


def test_which_atoms_a_spectrum_can_show(store, ether):
    molecule = store.get("molecule", store.get("candidate", ether)["molecule_id"])
    assert assignments.assignable(molecule, ["1H"]) == [0, 3, 4, 6, 7, 11, 12, 14, 15, 17, 18, 19]   # the atoms that carry hydrogens
    assert assignments.assignable(molecule, ["13C"]) == [0, 2, 3, 4, 5, 6, 7, 8, 10, 11, 12, 13, 15, 16, 18, 19]
    assert assignments.atom_names(molecule, [0, 1]) == ["C1", "O2"]


def test_positions_read_as_a_chemist_writes_them():
    assert assignments.peak_text({"peak": {"ppm": 7.412, "ppm2": 128.64}, "isotopes": ["1H", "13C"]}) == "7.41 / 128.6 ppm"
    assert assignments.peak_text({"peak": {"ppm": 128.64, "ppm2": None}, "isotopes": ["13C"]}) == "128.6 ppm (¹³C)"
    assert assignments.same_peak({"ppm": 7.41, "ppm2": 128.6}, {"ppm": 7.42, "ppm2": 128.7}, ["1H", "13C"])
    assert not assignments.same_peak({"ppm": 7.41, "ppm2": 128.6}, {"ppm": 7.41, "ppm2": 129.4}, ["1H", "13C"])
    assert not assignments.same_peak({"ppm": 7.41, "ppm2": None}, {"ppm": 7.41, "ppm2": 128.6}, ["1H", "13C"])
    region = {"ppm": 7.41, "ppm2": 128.6, "range": [7.3, 7.6], "range2": [127.0, 130.0]}   # dragged on a map
    assert assignments.same_peak(region, {"ppm": 7.55, "ppm2": 129.4}, ["1H", "13C"])
    assert not assignments.same_peak(region, {"ppm": 7.55, "ppm2": 131.0}, ["1H", "13C"])


def test_the_ratio_window_follows_a_chemists_assignment(store, ether, proton):
    """The amounts' windows sit where the markers are: the ether's O-CH3 assigned to the 3.83
    peak is integrated there, and the saved amounts of the earlier placement are no longer the current ones."""
    from reactionnmr import tubes

    def methoxy(result):
        row = next(row for row in result["tubes"][0]["measured"]["rows"] if row["id"] == ether)
        return next(signal for signal in row["signals"] if signal["observed_ppm"] and 3.5 < signal["observed_ppm"] < 4.)
    assert methoxy(tubes.compute(store))["observed_ppm"] == pytest.approx(3.74, abs=.02)
    assignments.assign(store, proton, {"ppm": 3.83, "ppm2": None}, ether, [0])
    assert tubes.current(store) is None
    moved = methoxy(tubes.compute(store))
    assert moved["located_by"] == "assignment" and moved["range_ppm"][0] < 3.83 < moved["range_ppm"][1]


@pytest.mark.parametrize("written, read", [
    ("1H", "1H"), ("1H NMR", "1H"), ("\u00b9H NMR (S1)", "1H"), ("proton", "1H"), ("13C{1H}", "13C"), ("DEPT-135", "13C"),
    ("19F", "19F"), ("31P{1H}", "31P"), ("1H-13C HSQC", "HSQC"), ("HMBC (S4)", "HMBC"), ("COSY", "COSY"),
    ("LC-MS", "LC-MS"), ("LCMS", "LC-MS"), ("LC/MS (ESI+)", "LC-MS"), ("HPLC", "HPLC"), ("GC-MS", "GC-MS"), ("IR", "IR")])
def test_the_technique_of_an_analysis_s_line_is_read_however_it_is_written(written, read):
    """A reply that said "1H NMR" for "1H" drew none of its assignments, and the app's own marks were already gone."""
    assert assignments._technique(written) == read


@pytest.mark.parametrize("written, read", [
    ("3.80 s, 3 H", (3.8, 3.8)), ("\u03b4 3.80 (s)", (3.8, 3.8)), ("ca. 7.2-7.5 m", (7.2, 7.5)), ("~ 2.17", (2.17, 2.17)),
    ("7.54\u20137.38 m", (7.38, 7.54)), ("\u22120.05 s", (-.05, -.05)), ("expected 7.27, under CHCl3", None),
    ("not located (under 7.2-7.5)", None), ("", None)])
def test_a_shift_is_read_behind_a_delta_or_about_and_words_of_absence_are_no_shift(written, read):
    assert assignments._shift(written) == read


@pytest.mark.parametrize("written, read", [
    ("4.31 min, m/z 330.2", 4.31), ("RT 4.31", 4.31), ("tR = 4.31 (ESI+)", 4.31), ("4.31, m/z 330", 4.31),
    ("retention time 12.4", 12.4), ("m/z 330.2 [M+H]+", None), ("330.2 (M+H)", None)])
def test_a_retention_time_is_read_with_or_without_the_word_min(written, read):
    assert assignments._minutes(written) == read


@pytest.mark.parametrize("written, read", [
    ("3.81, 52.1", [3.81, 52.1]), ("1H 3.81 / 13C 52.1", [3.81, 52.1]), ("\u03b4H 7.70, \u03b4C 128.4", [7.7, 128.4]),
    ("7.70, 6.45", [7.7, 6.45]), ("3.81", [3.81])])
def test_a_cross_peak_s_two_coordinates_are_read_past_the_names_of_the_nuclei(written, read):
    assert assignments._coordinates(written) == read


def test_a_mark_of_an_analysis_takes_its_atom_from_the_apps_match_and_no_match_is_drawn_itself():
    """When a found compound is selected, every peak of it is marked with its shape and atom numbers on every
    spectrum. A mark without a number takes the atoms of the app's match on that very peak (a range
    takes every match inside it), else of the nearest match no mark has taken, one match to one mark; a mark the
    analysis numbered keeps its own, and the atoms it holds go to no other mark. The app's matches are no marks."""
    def mark(ppm, atoms=(), span=None, compound="a"):
        return {"id": f"m{ppm}", "experiment_id": "s", "candidate_id": compound, "by": "analysis", "isotopes": ["1H"], "atom_ids": list(atoms),
                "peak": dict({"ppm": ppm, "ppm2": None}, **({"range": list(span)} if span else {}))}

    def match(ppm, atoms, compound="a"):
        return {"id": f"a{ppm}", "experiment_id": "s", "candidate_id": compound, "by": "app", "isotopes": ["1H"], "atom_ids": list(atoms),
                "peak": {"ppm": ppm, "ppm2": None}}
    theirs = [mark(3.80), mark(7.45, span=(7.38, 7.54)), mark(3.72), mark(6.45, atoms=[4]), mark(1.26), mark(2.05, compound="b")]
    apps = [match(3.805, [0]), match(7.40, [7, 11]), match(7.50, [8, 9, 10]), match(3.696, [12]), match(6.44, [4]),
            match(1.9, [20]), match(2.05, [1])]
    found = assignments.numbered(theirs, apps)
    assert [item["id"] for item in found] == [item["id"] for item in theirs] and all(item["by"] == "analysis" for item in found)
    atoms = {item["id"]: (item["atom_ids"], item.get("numbered_by")) for item in found}
    assert atoms["m3.8"] == ([0], "app") and atoms["m7.45"] == ([7, 8, 9, 10, 11], "app")
    assert atoms["m3.72"] == ([12], "app")           # the app had the methoxy on the line beside it: one signal
    assert atoms["m6.45"] == ([4], None)             # numbered by the analysis itself
    assert atoms["m1.26"] == ([], None)              # no match of the app's near it: its words alone
    assert atoms["m2.05"] == ([], None)              # another compound's match numbers nothing
    assert theirs[0]["atom_ids"] == []               # what was given is not changed
