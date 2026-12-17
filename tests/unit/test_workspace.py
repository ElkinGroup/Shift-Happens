"""The Analysis's workspace (workspace.build, workspace.brief) and the app's library its code imports (analysis_helper,
run through consult_tools.run_code in a real child interpreter). The tarragon example: 1H and two maps, no LC-MS run."""
import json
import re

import numpy as np
import pytest

from reactionnmr import analysis_helper, consult, consult_tools, sheet, signal_table, workspace
from reactionnmr.analysis import AnalysisController
from reactionnmr.example import unpack_example
from reactionnmr.store import Store


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    with Store(unpack_example(tmp_path_factory.mktemp("ws") / "tarragon.rnmr", "tarragon")) as store:
        yield store, workspace.build(store, tmp_path_factory.mktemp("folder"))


def test_the_workspace_holds_every_spectrum_on_the_axis_the_tools_read_with_its_referencing(built):
    store, found = built
    folder = found["folder"]
    data = consult.packet(store, unexplained=False)
    index = {entry["label"]: entry for entry in json.loads((folder / "spectra.json").read_text(encoding="utf-8"))["spectra"]}
    assert set(index) == {spectrum["label"] for spectrum in data["spectra"]} and not any("error" in entry for entry in index.values())
    for spectrum in data["spectra"]:
        entry = index[spectrum["label"]]
        reference = consult_tools._reference_entry(store, spectrum)
        assert entry["referencing"]["anchor"] == (reference.get("anchor") or "none") and entry["role"] == "reaction"
        assert all("assigned" not in peak for peak in entry["peaks"])   # the app's matches are its guess: app_guess.json
        if len(spectrum["isotopes"]) == 1:
            x, y, noise, _ = consult_tools._trace(store, spectrum)
            assert np.array_equal(np.load(folder / f"{spectrum['label']}.x.npy"), x) and np.array_equal(np.load(folder / f"{spectrum['label']}.npy"), y)
            assert entry["noise"] == noise
        else:
            (x, y), values, noise = consult._arrays(store, spectrum["experiment_id"])
            assert np.load(folder / f"{spectrum['label']}.npy").shape == values.shape and entry["noise"] == noise
            assert np.array_equal(np.load(folder / f"{spectrum['label']}.y.npy"), y)


def test_the_signals_are_the_typed_tables_by_its_ids_and_carry_the_apps_owner_only_where_it_owns_them(built):
    store, found = built
    sample = (store.list("analysis") or [{}])[-1]["sample_id"]
    table = signal_table.table(store, sample)
    ids = [item["id"] for spectrum in table["spectra"] for item in spectrum["items"]]
    assert sorted(found["signals"]) == sorted(ids) and found["signals"]["M1"]["ppm"] == table["spectra"][0]["items"][0]["ppm"]
    signals = json.loads((found["folder"] / "signals.json").read_text(encoding="utf-8"))
    assert all(("owner" in item) == (item.get("needs_owner") is False) for entry in signals["spectra"] if entry["kind"] == "1H" for item in entry["items"])
    guess = json.loads((found["folder"] / "app_guess.json").read_text(encoding="utf-8"))
    owned = [item["id"] for spectrum in table["spectra"] for item in spectrum["items"] if item.get("owner")]
    assert guess["note"] == workspace.GUESS and set(owned) <= set(guess["signal_owners"]) and [item["label"] for item in guess["listed"]] == list(found["listed"])
    scheme = json.loads((found["folder"] / "scheme.json").read_text(encoding="utf-8"))
    assert list(scheme["listed"]) == ["C1", "C2", "C3", "C4", "C5"] and scheme["analyzed_timepoint"] == found["timepoint"] == "T1"
    assert json.loads((found["folder"] / "ch_table.json").read_text(encoding="utf-8"))["rows"]


def test_the_first_message_is_short_names_every_file_and_function_and_leaves_the_guess_to_its_file(built):
    _, found = built
    text = workspace.brief(found)
    assert len(text) < workspace.TARGET_CHARS
    assert all(name in text for name in found["files"] if name != "app_guess.json") and text.count("app_guess.json") == 1
    assert all(f"app.{name}(" in text for name in analysis_helper.__all__)
    owned = sum(1 for item in found["signals"].values() if not item["needs_owner"])   # said as prepared; no owner or verdict list is asked for
    assert f"Owned: {owned} of the {len(found['signals'])} 1H signals" in text and "asks once" not in text and "verdict" not in text
    for item in found["signals"].values():   # every 1H entry and C-H row a line, so the first turns need not print them
        assert f"\n{workspace._signal_line(item)}\n" in text
    assert all(f"\n{workspace._row_line(row)}" in text for row in found["ch_rows"]) and found["ch_rows"]
    assert "can merge two signals into one entry or miss one" in text and "The arrays are the authority" in text
    assert found["overview"] == found["folder"] / "overview.png" and found["overview"].read_bytes()[:4] == b"\x89PNG"


def test_the_childs_code_imports_the_apps_library_and_integrates_as_the_integrate_tool_does(built):
    store, found = built
    data = consult.packet(store)
    said = consult_tools.integrate(store, data, "S1", [{"low_ppm": 3.55, "high_ppm": 3.7}, {"low_ppm": 1.2, "high_ppm": 1.3}], "local")
    tool = float(re.findall(r"^1\.3000 to 1\.2000 ppm: (-?[\d.]+)", said, re.M)[0])
    printed = consult_tools.run_code(found["folder"], "import app, reactionnmr\n"
                                                      "found = app.integrate('S1', [(3.55, 3.7), (1.2, 1.3)])\n"
                                                      "print(repr(found[1]['measured']['local'] / found[0]['measured']['local']))\n"
                                                      "print(reactionnmr.__file__)\n"
                                                      "open('kept.txt', 'w').write('x')\n")
    lines = printed.splitlines()
    assert lines[0].startswith("The code ran in ") and float(lines[1]) == pytest.approx(tool, rel=2e-3)   # areas to four digits
    assert lines[2].startswith("<app>")   # the child reads the app's own package, and no user folder is sent
    assert consult_tools.run_code(found["folder"], "print(open('kept.txt').read())").splitlines()[-1] == "x"   # files stay between calls


def test_results_print_short_with_every_value_and_index_as_dicts_lists_and_tuples(built, monkeypatch):
    """Tool results were 40-45 % of a run's final context, all of it written to the prompt cache (saved runs,
    2026-11-30): a list of dicts prints as one table, a dict without quoted keys, numpy scalars as plain numbers."""
    _, found = built
    monkeypatch.setattr(analysis_helper, "FOLDER", found["folder"])
    analysis_helper._json.cache_clear()
    analysis_helper._MAPS.clear()
    windows = analysis_helper.integrate("S1", [(3.55, 3.7), (1.2, 1.3), (6.0, 6.1)])
    lines = repr(windows).splitlines()
    header = lines[0].split("| ")[-1].split()
    assert len(lines) == 4 and "'" not in lines[0] and {"low", "high", "area", "measured.local", "measured.flat"} <= set(header)
    for window, line in zip(windows, lines[1:]):
        for key, value in zip(header, line.split()):
            if key in ("low", "high", "area", "measured.local", "measured.flat"):
                outer, _, inner = key.partition(".")
                assert float(value) == (window[outer][inner] if inner else window[outer])   # the value itself, not a rounding of it
    assert json.loads(json.dumps(windows)) == windows and windows[0]["measured"]["local"] and windows[:2][1] == windows[1]
    assert repr(windows[0]).startswith("{low: ") and "'" not in repr(windows[0]).split("says")[0]
    peaks = analysis_helper.map_peaks(next(entry["label"] for entry in analysis_helper.spectra() if entry["kind"] == "HSQC"))
    first = peaks[0]
    f2, f1, height, over, sign = first
    assert isinstance(first, tuple) and first[0] == f2 and repr(first) == f"({f2}, {analysis_helper._number(f1)}, {height}, {over}, {sign})"
    named = repr(peaks[:3]).splitlines()[0].replace("| ", "").split()   # a column every row shares comes first as key=value
    assert {name.split("=")[0] for name in named} == set(analysis_helper.Peak.FIELDS) and len(repr(peaks[:3]).splitlines()) == 4
    assert [analysis_helper._number(value) for value in (21760000., 3510., 4., .00001234, .6683)] == ["2.176e7", "3510", "4", "1.234e-5", "0.6683"]
    printed = consult_tools.run_code(found["folder"], "import numpy as np\nprint(repr(np.float64(2.5)), [np.float32(1.25)])")
    assert printed.splitlines()[-1] == "2.5 [1.25]"


def test_amounts_divide_by_hydrogens_and_a_figure_is_handed_on_once(built, monkeypatch):
    _, found = built
    monkeypatch.setattr(analysis_helper, "FOLDER", found["folder"])
    analysis_helper._json.cache_clear()
    one, = analysis_helper.amounts("S1", (1.2, 1.3, 3), [(3.55, 3.7, 2)])
    standard, window = analysis_helper.integrate("S1", [(1.2, 1.3), (3.55, 3.7)])
    for how in analysis_helper.BASELINES:   # the standard by the same baseline
        assert one["measured"][how] == pytest.approx(window["measured"][how] / standard["measured"][how] * 3 / 2, rel=1e-3)
    assert one["sd"] > 0
    assert analysis_helper.fit_lines("S1", 3.55, 3.7)[0]["height"] > 5
    maps = [entry["label"] for entry in analysis_helper.spectra() if len(entry["isotopes"]) == 2]
    assert all(peak[3] >= consult_tools.MAP_SNR for peak in analysis_helper.map_peaks(maps[0]))
    consult_tools.take_picture()
    consult_tools.run_code(found["folder"], "import app\napp.plot('S1', 0, 9)")
    assert consult_tools.take_picture()[:4] == b"\x89PNG"
    consult_tools.run_code(found["folder"], "print(1)")
    assert consult_tools.take_picture() is None   # the earlier call's figure is not sent again


def test_the_closing_pass_prints_each_signals_map_columns_with_what_the_picker_passed_over(built):
    """Reports said "no cross-peak" after asking the maps at a few shifts; an audit found the peaks."""
    store, found = built
    first = json.loads((found["folder"] / "signals.json").read_text(encoding="utf-8"))["spectra"][0]["items"][0]
    printed = consult_tools.run_code(found["folder"], f"import app; print(app.open_pass(['{first['id']}']))")
    lines = printed.splitlines()[1:]
    assert lines[0].startswith(f"{first['id']} {first['ppm']:.3f}")
    maps = [entry for entry in json.loads((found["folder"] / "spectra.json").read_text(encoding="utf-8"))["spectra"] if len(entry["isotopes"]) == 2]
    assert maps and all(any(line.strip().startswith(f"{entry['label']} {entry['kind']}: ")
                            or line.strip().startswith("outside the map: ") and f"{entry['label']} {entry['kind']}" in line for line in lines) for entry in maps)
    assert consult_tools.run_code(found["folder"], "import app; print(app.open_pass(['M9999']))").splitlines()[-1] == "No such signal."


def test_the_coverage_check_reads_the_report_file_and_lists_what_no_compound_uses(built):
    store, found = built
    report = {"compounds": [{"name": "Anisole", "smiles": "COc1ccccc1", "confidence": "certain",
                             "assignments": [{"atoms": "OCH3", "nucleus": "1H", "shift": "3.79 s, 3 H"}, {"atoms": "OCH3", "nucleus": "13C", "shift": "55.2"},
                                             {"atoms": "ring", "nucleus": "1H", "shift": "6.85-7.30 m"}]}], "sets": []}
    (found["folder"] / "report.json").write_text(json.dumps(report), encoding="utf-8")
    printed = consult_tools.run_code(found["folder"], "import app; print(app.coverage('report.json'))").splitlines()[1:]
    assert printed[0] == "Anisole: 1 of 5 distinct carbons and 2 of 4 hydrogen-bearing positions assigned"
    assert any(line.startswith("1H regions no compound uses (") for line in printed) and any(line.startswith("HSQC cross-peaks no compound uses (") for line in printed)


def test_coverage_is_measured_on_the_spectrum_and_takes_a_light_draft(built):
    """Found 2026-11-29: table-based unused lists hid signals inside owned or merged entries; the arrays are the authority."""
    _, found = built
    folder = found["folder"]
    nothing = analysis_helper._unused(folder, {"compounds": []})[0]
    assert nothing and all(region["height_snr"] >= analysis_helper.SNR and region["low"] <= region["ppm"] <= region["high"] for region in nothing)
    assert [region["area_share"] for region in nothing] == sorted((region["area_share"] for region in nothing), reverse=True)
    assert set(nothing[0]) >= {"ppm", "low", "high", "height_snr", "area_share", "spectrum"} and sum(region["area_share"] for region in nothing) <= 1.0001
    top = nothing[0]
    named = [item for item in found["signals"].values() if item["range_ppm"][0] - .002 <= top["ppm"] <= item["range_ppm"][1] + .002]
    assert named and top["ids"] and set(top["ids"]) & {item["id"] for item in named}
    draft = {"compounds": [{"name": "x", "smiles": "C", "signals": [item["id"] for item in named]}]}
    (folder / "draft.json").write_text(json.dumps(draft), encoding="utf-8")
    left = analysis_helper._unused(folder, "draft.json")[0]
    assert all(not region["low"] <= top["ppm"] <= region["high"] for region in left)   # what the draft names is taken out
    assert sum(region["area_share"] for region in left) < sum(region["area_share"] for region in nothing)
    every = {"compounds": [{"name": "all", "signals": list(found["signals"])}]}
    assert sum(region["area_share"] for region in analysis_helper._unused(folder, every)[0]) < sum(region["area_share"] for region in left)
    printed = consult_tools.run_code(folder, "import app; print(app.coverage('draft.json'))")
    assert "1H regions no compound uses (" in printed and f"{left[0]['ppm']:.3f} (" in printed


def test_free_signals_are_grouped_by_couplings_that_exactly_two_share(tmp_path):
    """A vinyl group: 6.6 dd (16.5, 9.6), 6.2 d 16.5 and 5.9 d 9.6 are one group; a 12.2 Hz coupling three multiplets
    share links none of them, and a signal the app owns is no member."""
    x = np.linspace(-1, 12, 20000)
    np.save(tmp_path / "S1.x.npy", x)
    np.save(tmp_path / "S1.npy", np.random.default_rng(1).normal(0, 1, len(x)))
    (tmp_path / "spectra.json").write_text(json.dumps({"spectra": [{"label": "S1", "kind": "1H", "isotopes": ["1H"], "timepoint": "T1",
                                                                    "role": "reaction", "frequency_mhz": 400., "noise": 1.}]}), encoding="utf-8")

    def item(name, ppm, couplings, owned=False):
        return {"id": name, "ppm": ppm, "range_ppm": [ppm - .03, ppm + .03], "couplings_hz": couplings, "snr": 300, "area": 1.,
                "hydrogens": 1., "needs_owner": not owned}

    items = [item("M1", 6.6, [16.5, 9.6]), item("M2", 6.2, [16.4]), item("M3", 5.9, [9.7]),
             item("M4", 3.0, [12.2]), item("M5", 2.0, [12.2]), item("M6", 1.0, [12.3]), item("M7", 7.26, [16.5], owned=True)]
    (tmp_path / "signals.json").write_text(json.dumps({"spectra": [{"label": "S1", "kind": "1H", "timepoint": "T1", "analyzed": True,
                                                                    "items": items}]}), encoding="utf-8")
    found = analysis_helper._groups(tmp_path)
    assert len(found) == 1 and [member["item"]["id"] for member in found[0]["members"]] == ["M1", "M2", "M3"]
    assert {why for _, _, why in found[0]["links"]} == {"J 16.4", "J 9.6"} or {why for _, _, why in found[0]["links"]} == {"J 16.5", "J 9.6"}
    assert found[0]["ratio"] == "1:1:1" and found[0]["hydrogens"] == 3.
    assert analysis_helper._groups_text(found)[0].startswith("G1: 6.600 M1, 6.200 M2, 5.900 M3 | ")


def _lorentz(x, ppm, hz, height, mhz=400.):
    return height / (1 + ((x - ppm) * mhz / (hz / 2)) ** 2)


@pytest.fixture
def flank(tmp_path, monkeypatch):
    """A 1H workspace: an isolated line at 2.0 (1,000x noise), a 100x line at 5.0 on the flank of a 30,000x line 12 Hz
    away, and the medium's subtraction (residual) taking that tall line off."""
    x = np.linspace(0, 10, 40001)
    tall = _lorentz(x, 5.03, 1., 30000.)
    y = _lorentz(x, 2., 1., 1000.) + _lorentz(x, 5., 1., 100.) + tall + np.random.default_rng(3).normal(0, 1, len(x))
    np.save(tmp_path / "S1.x.npy", x)
    np.save(tmp_path / "S1.npy", y)
    np.save(tmp_path / "S1.residual.npy", y - tall)
    (tmp_path / "spectra.json").write_text(json.dumps({"spectra": [{"label": "S1", "kind": "1H", "isotopes": ["1H"], "timepoint": "T1", "role": "reaction",
                                                                    "frequency_mhz": 400., "noise": 1., "residual_noise": 1.}]}), encoding="utf-8")
    items = [{"id": name, "ppm": ppm, "range_ppm": [ppm - .004, ppm + .004], "area": 1., "hydrogens": 1., "relative": 1., "snr": 1.}
             for name, ppm in (("M1", 2.), ("M2", 5.), ("M3", 5.03))]
    (tmp_path / "signals.json").write_text(json.dumps({"spectra": [{"label": "S1", "kind": "1H", "timepoint": "T1", "analyzed": True,
                                                                    "items": items}]}), encoding="utf-8")
    monkeypatch.setattr(analysis_helper, "FOLDER", tmp_path)
    analysis_helper._json.cache_clear()
    return tmp_path, items


def test_integrals_come_by_every_baseline_and_array_and_a_disagreement_is_said_with_its_usual_cause(flank):
    """Plan 2.6: local read 14-40 % low beside a neighbor, flat 4x high beside a huge solvent line; the median of the three
    kept 8.0 % mean relative error on five known terpene mixtures (7.4-9.4 % for one baseline alone)."""
    alone, beside = analysis_helper.integrate("S1", [(1.99, 2.01), (4.99, 5.01)])
    assert set(alone["measured"]) == set(analysis_helper.BASELINES) == set(alone["residual"]) and alone["ratio"] == 1.
    assert alone["spread"] < analysis_helper.SPREAD and "says" not in repr(alone)   # agreeing baselines: no words
    assert alone["area"] == float(np.median(list(alone["measured"].values()))) and alone["low"] == 1.99
    assert beside["spread"] > analysis_helper.SPREAD and beside["says"].startswith("The baselines disagree by ")
    assert "the medium's subtraction changes it" in beside["says"]   # the tall line is the medium's: the residual differs
    assert 0.08 < max(beside["residual"].values()) / alone["area"] < .12   # without it, a tenth of the isolated line
    one, = analysis_helper.amounts("S1", (1.99, 2.01, 10), [(4.99, 5.01, 1)])
    assert one["residual"]["local"] == pytest.approx(10 * beside["residual"]["local"] / alone["residual"]["local"], rel=1e-3)
    assert one["amount"] == float(np.median(list(one["measured"].values()))) and one["says"] and one["sd"] > 0


def test_a_neighbor_is_fitted_and_taken_off_before_integrating_and_lines_fit_where_they_are_placed(flank):
    alone, = analysis_helper.integrate("S1", [(1.99, 2.01)])
    found = analysis_helper.integrate_without("S1", 4.99, 5.01, [5.03])
    assert found["area"] / alone["area"] == pytest.approx(.1, rel=.05) and found["spread"] < analysis_helper.SPREAD
    assert found["removed"][0]["ppm"] == 5.03 and found["removed_share"] > .3 and set(found["before"]) == set(found["after"])
    fitted = analysis_helper.fit_at("S1", 1.99, 2.01, [2.0003])
    line, = fitted["lines"]
    assert line["ppm"] == 2.0 and line["width_hz"] == pytest.approx(1., rel=.05) and line["height"] == pytest.approx(1000, rel=.03)
    assert fitted["misfit"] < 2 and isinstance(line["height"], int)
    assert analysis_helper.fit_at("S1", 1.99, 2.01, [2.], width=3.)["lines"][0]["width_hz"] == pytest.approx(3., rel=.01)   # a width given is kept


def test_a_table_entry_on_a_taller_neighbors_flank_is_marked_and_given_no_size(flank):
    folder, items = flank
    sized = {item["id"]: item for item in analysis_helper._sized(folder, "S1", items)}
    assert sized["M2"]["flank_of"] == "M3" and sized["M2"]["area"] is sized["M2"]["hydrogens"] is sized["M2"]["relative"] is None
    assert "flank_of" not in sized["M1"] and sized["M1"]["area"] == 1. and "flank_of" not in sized["M3"]
    assert "flank of M3 100x" in workspace._signal_line(dict(sized["M2"], snr=100))


def test_map_peaks_come_rounded_and_map_table_prints_the_tallest_compactly(built, monkeypatch):
    _, found = built
    monkeypatch.setattr(analysis_helper, "FOLDER", found["folder"])
    analysis_helper._json.cache_clear()
    analysis_helper._MAPS.clear()
    hsqc = next(entry["label"] for entry in analysis_helper.spectra() if entry["kind"] == "HSQC")
    peaks = analysis_helper.map_peaks(hsqc)
    assert all(peak[0] == round(peak[0], 3) and peak[1] == round(peak[1], 1) and isinstance(peak[2], int) for peak in peaks)
    text = analysis_helper.map_table(hsqc, most=10)
    lines = text.splitlines()
    assert lines[0].startswith(f"{hsqc} HSQC: the 10 tallest of {len(peaks)} maxima") and sum(line.count("(") for line in lines[1:-1]) == 10
    assert lines[-1].startswith(f"and {len(peaks) - 10} smaller maxima") and len(text) < 1000


def test_the_childs_python_has_np_trapz_and_draws_several_windows_in_one_picture(built):
    _, found = built
    printed = consult_tools.run_code(found["folder"], "import numpy as np\nprint(np.trapz([1., 2., 3.]))")
    assert printed.splitlines()[-1] == "4.0"   # numpy 2 dropped the name; the model's code kept writing it
    consult_tools.take_picture()
    consult_tools.run_code(found["folder"], "import app\napp.plot_windows('S1', [(0.5, 1.5), (3., 4.), (6., 7.), (7., 8.)])")
    assert consult_tools.take_picture()[:4] == b"\x89PNG"


def test_a_workspace_built_before_the_comparison_matches_one_built_after_once_the_comparison_is_added(tmp_path, monkeypatch):
    """Data first: the Analysis starts on a workspace built before the app's comparison is saved;
    add_comparison then writes the comparison's parts, after which every file is the one a build after it writes."""
    from reactionnmr import assignments, screening_workflow
    with Store(unpack_example(tmp_path / "a.rnmr", "tarragon")) as store:
        after = workspace.build(store, tmp_path / "after")
        late = [item for item in store.list("candidate") if item.get("included", True)][-1]
        listing = store.list
        with monkeypatch.context() as hidden:   # as before the comparison: no comparison saved, its last listed compound not yet listed
            hidden.setattr(assignments, "current_screen", lambda store: None)
            hidden.setattr(screening_workflow, "saved_screen", lambda store, sample=None: None)
            hidden.setattr(store, "list", lambda kind, **filters: [item for item in listing(kind, **filters) if item.get("id") != late["id"]]
                           if kind == "candidate" else listing(kind, **filters))
            before = workspace.build(store, tmp_path / "before")
        assert late["id"] not in {entry["id"] for entry in before["listed"].values()}
        changes = workspace.add_comparison(store, before)
        again = workspace.add_comparison(store, before)
    names = sorted(path.name for path in (tmp_path / "after").iterdir())
    assert names == sorted(path.name for path in (tmp_path / "before").iterdir())
    assert [name for name in names if (tmp_path / "after" / name).read_bytes() != (tmp_path / "before" / name).read_bytes()] == []
    assert {"app_guess.json", "scheme.json"} <= set(changes["files"]) and changes["moved"] == [] and changes["relabeled"] == []
    assert [item["label"] for item in changes["added"]] == [label for label, entry in after["listed"].items() if entry["id"] == late["id"]]
    assert before["listed"] == after["listed"] and before["ch_rows"] == after["ch_rows"]
    assert again["files"] == [] and again["added"] == []   # nothing new: nothing rewritten


def test_the_acquisition_settings_and_the_apps_sentence_reach_the_workspace():
    said = consult_tools.acquisition_settings({"relaxation_delay_s": 1., "acquisition_time_s": 4.2, "pulse_program": "zg45", "scans": 8.}, "1H")
    assert said["pulse_degrees"] == 45 and said["repetition_s"] == 5.2 and said["scans"] == 8 and "reads 14% low" in said["says"]
    assert consult_tools.acquisition_settings({"relaxation_delay_s": 2., "pulse_program": "zgpg30"}, "13C") == {"repetition_s": 2.}
    assert consult_tools.acquisition_settings({"acquired_at": "2025-11-08"}, "1H") == {"says": "not recorded in the file: whether slowly relaxing protons read low is not known"}
    entry = {"label": "S1", "kind": "1H", "timepoint": "T1", "role": "reaction", "frequency_mhz": 400., "noise": 1., "referencing": {},
             "acquisition": said}
    assert "45° every 5.2 s 8 scans" in workspace._spectrum_line(entry)


def test_an_amount_stands_on_the_baselines_that_can_be_measured(flank, monkeypatch):
    """Code review, 2026-11-30: one baseline or array that cannot be measured (the unit's line taken by the medium's
    subtraction) failed every amount; it is left out and said."""
    from reactionnmr import consult_tools
    measure = consult_tools.per_standard

    def per_standard(x, y, noise, standard, windows, baseline, label="the spectrum"):
        if baseline == "ends":
            raise ValueError("The standard's window holds no signal.")
        return measure(x, y, noise, standard, windows, baseline, label)
    monkeypatch.setattr(consult_tools, "per_standard", per_standard)
    one, = analysis_helper.amounts("S1", (1.99, 2.01, 10), [(4.99, 5.01, 1)])
    assert set(one["measured"]) == {"local", "flat"} and one["left_out"] == [
        "measured ends: The standard's window holds no signal.", "residual ends: The standard's window holds no signal."]


def test_a_workspace_made_ahead_is_the_one_a_click_builds_and_holds_only_while_the_experiment_is_unchanged(tmp_path, monkeypatch):
    """Made after an analysis ends, the workspace is moved into the Analysis's folder at its click: the same files and
    brief as one built then, in a fraction of a second. A write to the experiment since (or a take before) leaves it."""
    import hashlib
    import tempfile
    (tmp_path / "temp").mkdir()
    monkeypatch.setattr(tempfile, "gettempdir", lambda: str(tmp_path / "temp"))

    def digests(folder):
        return {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in folder.iterdir() if path.is_file()}
    with Store(unpack_example(tmp_path / "tarragon.rnmr", "tarragon")) as store:
        workspace.build_ahead(store)
        quick = workspace.quick_ahead(store)   # Quick analysis's packet, pictures and question, read and left
        live = consult.packet(store, unexplained=False)
        live["suggestions"] = sheet.suggestions(store)
        assert quick["data"] == live and quick["text"] == consult.quick_prepare(AnalysisController(store), live)["text"] and quick["images"]
        made = workspace.take_ahead(store, tmp_path / "taken")
        built = workspace.build(store, tmp_path / "built")
        assert made is not None and made["folder"] == tmp_path / "taken" and made["overview"].parent == tmp_path / "taken"
        assert digests(tmp_path / "taken") == digests(tmp_path / "built") and workspace.brief(made) == workspace.brief(built)
        assert workspace.take_ahead(store, tmp_path / "again") is None   # taken once
        workspace.build_ahead(store)
        store.put("note", {"id": "a", "text": "changed"})
        assert workspace.take_ahead(store, tmp_path / "late") is None and not (tmp_path / "late").exists()
        assert workspace.quick_ahead(store) is None


def test_what_the_code_prints_names_no_folder_of_this_computer(built):
    """An error in the model's code names the interpreter's files, which an installed copy keeps under the user's
    profile: the Python's folders and the home folder are sent as words, however the path is written."""
    import os
    import sys
    from pathlib import Path
    _, found = built
    printed = consult_tools.run_code(found["folder"], "import json, os, statistics, sys\n"
                                                      "print(sys.executable)\n"
                                                      "print(json.dumps(sys.prefix), sys.prefix.replace(os.sep, '/'))\n"
                                                      "print(statistics.__file__)\n"
                                                      "print(os.path.join(os.path.expanduser('~'), 'Documents'))\n")
    lines = printed.splitlines()
    assert lines[1].startswith("<python>") and lines[2].startswith('"<python>" <python>') and lines[4].startswith("<home>")
    low = printed.lower().replace("\\\\", "\\").replace("/", os.sep)
    assert all(str(place).lower() not in low for place in (Path.home(), sys.prefix, sys.base_prefix))
