"""The interface, exports, LC-MS, batch and update code: what an audit found wrong in them, each as a test."""
from __future__ import annotations

import re
import sys
import time

import numpy as np
from PySide6.QtWidgets import QApplication, QFileDialog, QMessageBox

from reactionnmr import html_export
from reactionnmr.example import example_path
from reactionnmr.ui.workbench import experiments_menu


def wait_for(condition, seconds=60.):
    """Run the application's events until ``condition()`` holds; fail when it does not within ``seconds``."""
    deadline = time.monotonic() + seconds
    while not condition() and time.monotonic() < deadline:
        QApplication.processEvents()
        time.sleep(.01)
    assert condition()


# ---- Export interactive HTML ----------------------------------------------------------------------------------------

def test_export_interactive_html_from_the_menu_writes_the_file_and_says_so(tmp_path, monkeypatch):
    folder, target = example_path(tmp_path / "example"), tmp_path / "viewing copy.html"
    raised, said = [], []
    monkeypatch.setattr(sys, "excepthook", lambda kind, error, trace: raised.append(error))
    monkeypatch.setattr(QFileDialog, "getSaveFileName", staticmethod(lambda *args, **kwargs: (str(target), "")))
    monkeypatch.setattr(QMessageBox, "information", staticmethod(lambda parent, title, text, *args, **kwargs: said.append(title)))
    monkeypatch.setattr(QMessageBox, "warning", staticmethod(lambda parent, title, text, *args, **kwargs: said.append(text)))
    assert experiments_menu.export_html_dialog(None, folder) is not None
    wait_for(lambda: said or raised)
    assert not raised and said == ["Interactive HTML saved"]
    assert target.stat().st_size > 10_000


def test_html_export_carries_the_saved_words_the_lc_run_and_each_map_the_right_way_round(tmp_path):
    payload = html_export.build_payload(example_path(tmp_path / "example", "photoredox"))
    words = {item["word"] for item in payload["compounds"]}
    assert "Found" in words and "Not found" in words and "Not analyzed yet" not in words
    assert payload["headline"] and any(item["ratio"].startswith("ratio ") for item in payload["scheme"]["right"])
    run, = payload["lcms"]
    assert run["trace_label"] == "254 nm" and len(run["x"]) > 100
    assert run["peaks"] and any(peak["ions"] for peak in run["peaks"])
    assert all(peak["start"] <= peak["rt"] <= peak["end"] for peak in run["peaks"])
    hsqc = next(item for item in payload["spectra"] if item["kind"] == "HSQC")
    assert hsqc["isotopes"] == ["1H", "13C"]   # 1H along x with the 1H trace above it, 13C along y
    assert hsqc["contours"]["x_range"][1] < 20 < hsqc["contours"]["y_range"][1]


def test_html_export_draws_a_cross_peak_at_its_own_shifts():
    x, y = np.linspace(0., 10., 64), np.linspace(0., 200., 32)
    data = np.exp(-((x[None, :] - 2.) / .4) ** 2 - ((y[:, None] - 150.) / 12.) ** 2)   # [y, x], as a spectrum is kept
    contours = html_export._extract_2d_contours([x, y], data)
    points = np.array([point for line in contours["pos"] for point in line])
    assert len(points) and np.all(np.abs(points[:, 0] - 2.) < 1.5) and np.all(np.abs(points[:, 1] - 150.) < 45.)
    assert contours["x_range"] == [0., 10.] and contours["y_range"] == [0., 200.]


def test_html_export_inserts_no_text_of_the_experiment_as_markup():
    inserted = re.findall(r"\$\{\{(.*?)\}\}", html_export._HTML_TEMPLATE)
    own = {"c.color", "c.svg", 'item.svg || ""'}   # the app's own markup: a palette color, RDKit's drawings
    assert len(inserted) > 10 and all(text.startswith("esc(") or text in own for text in inserted)
    assert "const esc = " in html_export._HTML_TEMPLATE


# ---- batch ----------------------------------------------------------------------------------------------------------

def _chromatogram(path):
    minutes = np.linspace(0., 5., 301)
    signal = 100. * np.exp(-((minutes - 2.) / .05) ** 2 / 2)
    path.write_text("Time (min),UV (mAU)\n" + "\n".join(f"{a:.4f},{b:.4f}" for a, b in zip(minutes, signal)), encoding="utf-8")


def test_a_timepoint_line_reads_no_file_outside_its_bundle(tmp_path):
    from reactionnmr import batch
    from reactionnmr.providers import load_settings
    from reactionnmr.store import Store
    bundle, outside = tmp_path / "bundle", tmp_path / "elsewhere"
    bundle.mkdir()
    outside.mkdir()
    _chromatogram(outside / "private_run.csv")
    _chromatogram(bundle / "own_run.csv")
    (bundle / "scheme.txt").write_text(
        "name: test\nstarting material: c1ccccc1 benzene\n"
        f"timepoint: crude (reaction): ../elsewhere/private_run.csv, {outside / 'private_run.csv'}\n"
        "timepoint: later (reaction): own_run.csv\n", encoding="utf-8")
    read = batch.read_bundle(bundle, tmp_path / "experiment.rnmr")
    assert sum("lies outside the bundle; it was not read" in note for note in read["notes"]) == 2
    with Store(tmp_path / "experiment.rnmr") as store:
        runs = [load_settings(store).get("lcms_source"), *(run.get("lcms_source") for run in store.list("lcms-run"))]
    assert [name for name in runs if name] == ["own_run.csv"]


class _NoStore:
    """An experiment's store that holds nothing, for a batch whose analyses are stood in for."""
    opened = staticmethod(lambda: None)

    def __init__(self, path):
        pass

    def __enter__(self):
        type(self).opened()
        return self

    def __exit__(self, *raised):
        return False


def _stood_in_batch(tmp_path, monkeypatch, run, count=3):
    """A batch of ``count`` waiting reactions whose analysis is ``run(batch, runner)``: no process, no model, no key."""
    from reactionnmr import analysis, batch, headless
    from reactionnmr import store as store_module
    from reactionnmr.ui.workbench import runner as runner_module
    made = batch.Batch(tmp_path / "batch")
    made._rows.extend({"id": f"r{number}", "name": f"vial {number}", "bundle": "", "experiment": f"experiment {number}",
                       "state": "waiting", "progress": "", "fraction": 0., "minutes": None, "summary": None, "notes": [],
                       "error": ""} for number in range(1, count + 1))

    class Runner:
        ran = []

        def __init__(self, controller, heard, consultation=None, analysed=False):
            self.heard, self.consulting = heard, consultation is not None

        def run(self):
            Runner.ran.append(self)
            run(made, self)

        def cancel(self):
            pass

    monkeypatch.setattr(_NoStore, "opened", staticmethod(lambda: None))
    monkeypatch.setattr(store_module, "Store", _NoStore)
    monkeypatch.setattr(analysis, "AnalysisController", lambda store: object())
    monkeypatch.setattr(headless, "number_markers", lambda controller: None)
    monkeypatch.setattr(runner_module, "Runner", Runner)
    monkeypatch.setattr(runner_module, "Consulting", lambda holder, key: object())
    monkeypatch.setattr(batch, "summarize", lambda store, screen_of=None: {})
    return made, Runner


def test_a_batch_stopped_in_its_first_round_leaves_no_reaction_running(tmp_path, monkeypatch):
    def run(batch, runner):
        if len(ran) == 2:   # Stop is pressed while the second reaction's own analysis ends
            batch.cancel()
        runner.heard("finished", [])

    batch, runner = _stood_in_batch(tmp_path, monkeypatch, run)
    ran = runner.ran
    batch._run("a key", 0., 1)   # a key and several waiting reactions: analyzed together, one at a time
    assert [row["state"] for row in batch.reactions()] == ["waiting", "waiting", "waiting"]
    assert not any(one.consulting for one in ran)   # no reaction was sent to the model after Stop
    batch.remove("r1")
    assert [row["id"] for row in batch.reactions()] == ["r2", "r3"]


def test_stop_while_a_reaction_is_being_opened_stops_it_and_its_analysis_never_runs(tmp_path, monkeypatch):
    from reactionnmr.ui.workbench.runner import STOPPED
    batch, runner = _stood_in_batch(tmp_path, monkeypatch, lambda batch, one: one.heard("finished", []), count=2)
    # the worker has taken the reaction and is opening its experiment; it has built no runner yet
    monkeypatch.setattr(_NoStore, "opened", staticmethod(lambda: batch.cancel("r1")))
    batch._run(None, 0., 1)
    first, second = batch.reactions()
    assert (first["state"], first["error"]) == ("stopped", STOPPED)
    assert second["state"] == "done" and len(runner.ran) == 1   # the other reaction went on; the batch was not stopped
    monkeypatch.setattr(_NoStore, "opened", staticmethod(batch.cancel))
    batch.retry("r1")
    batch._cancelled.clear()
    batch._run("a key", 0., 1)
    assert batch.reactions()[0]["state"] == "stopped" and len(runner.ran) == 1


def test_stop_in_the_pooling_round_ends_the_round_and_keeps_each_reaction_done(tmp_path, monkeypatch):
    from reactionnmr import batch as batch_module
    from reactionnmr.ui.workbench import runner as runner_module
    batch, _ = _stood_in_batch(tmp_path, monkeypatch, None, count=2)
    for row in batch._rows:
        row["state"] = "done"

    def stopped(*args, **kwargs):
        raise runner_module.Cancelled()

    monkeypatch.setattr(batch_module, "pool", lambda done: {row["name"]: ["a structure"] for row in done})
    monkeypatch.setattr(batch_module, "_reaction_facts", lambda row, runs=True: {"name": row["name"]})
    monkeypatch.setattr(runner_module, "analyse", stopped)
    batch._pool_round()
    assert [row["state"] for row in batch.reactions()] == ["done", "done"]
    assert all(row["notes"] == ["1 structure from the other reactions of the batch listed; the batch was stopped before "
                                "they were compared."] for row in batch.reactions())


def test_the_compounds_of_a_batch_do_not_depend_on_the_order_of_its_reactions():
    import itertools

    from reactionnmr import batch
    # one compound drifting through three vials: the first and the last elute further apart than batch.RT_MATCH
    vials = [{"vial": vial, "retention_time_min": minutes, "uv": {"lambda_max_nm": 254, "share": .1}, "neutral_mass": 200.1}
             for vial, minutes in (("A", 1.000), ("B", 1.025), ("C", 1.050))]
    grouped = {str(sorted(sorted(part["vial"] for part in feature["members"].values()) for feature in batch._features(list(enumerate(order)))))
               for order in itertools.permutations(vials)}
    assert len(grouped) == 1


def test_a_text_chromatogram_with_decimal_commas_is_read_as_its_numbers(tmp_path):
    from reactionnmr.adapters.chromatography import read_chromatography
    minutes = np.linspace(0., 5., 301)
    signal = 100. * np.exp(-((minutes - 2.) / .05) ** 2 / 2)
    rows = [f"{at:.4f};{height:.4f}" for at, height in zip(minutes, signal)]
    for name, lines in (("comma.csv", ["Time (min);UV (mAU)"] + [row.replace(".", ",") for row in rows]),
                        ("tabs.txt", ["Time (min)\tUV (mAU)"] + [row.replace(".", ",").replace(";", "\t") for row in rows]),
                        ("point.csv", ["Time (min),UV (mAU)"] + [row.replace(";", ",") for row in rows])):
        (tmp_path / name).write_text("\n".join(lines), encoding="utf-8")
        trace = read_chromatography(tmp_path / name)["run"]["detectors"][0]
        top = int(np.argmax(trace["data"][:, 0]))
        assert len(trace["time_min"]) == 301 and float(trace["time_min"][-1]) == 5., name
        assert abs(float(trace["time_min"][top]) - 2.) < .01 and abs(float(trace["data"][top, 0]) - 100.) < .01, name


# ---- the session ----------------------------------------------------------------------------------------------------

def _import(session, path):
    heard = []
    session.imported.connect(heard.append)
    session.import_paths([path])
    wait_for(lambda: heard)
    session.imported.disconnect(heard.append)
    assert heard[0]["lcms"] and not heard[0]["errors"]


def test_a_replaced_lc_run_is_shown_and_takes_nothing_drawn_on_the_run_before_it(tmp_path):
    import made_up_result_set
    from reactionnmr.ui.workbench.session import LCMS_ID, Session
    first = made_up_result_set.write(tmp_path, "sample-A", [{"rt": 2.0, "uv": 120., "ions": {"+": {163.1: 4e5}}}], gradient_back_min=5.2)
    other = made_up_result_set.write(tmp_path, "sample-B", [{"rt": 4.2, "uv": 80., "ions": {"+": {333.3: 3e5}}}], gradient_back_min=5.2, seed=5)
    drawn = {"anchors": [], "spans": [], "drops": [], "skims": [], "edited": True}
    session = Session(tmp_path / "made.rnmr")
    try:
        _import(session, first)
        assert session.spectrum(LCMS_ID)["source"] == "sample-A.rslt"
        session.set_lc_integration(LCMS_ID, "DAD1E", drawn)
        session.add_lc_peaks(LCMS_ID, [{"trace": "DAD1E", "minutes": 2.0, "height": 120., "mz": None}])
        _import(session, first)   # the same run read again: the chemist's work on it stays
        assert session.lc_integrations(LCMS_ID) == {"DAD1E": drawn} and len(session.lc_peaks(LCMS_ID)) == 1
        _import(session, other)
        assert session.spectrum(LCMS_ID)["source"] == "sample-B.rslt"
        assert session.lc_integrations(LCMS_ID) == {} and session.lc_peaks(LCMS_ID) == []
    finally:
        session.close()


# ---- the LC-MS viewer -----------------------------------------------------------------------------------------------

def test_a_mass_link_goes_to_the_peak_with_that_ion_and_draws_its_preview(tmp_path):
    import made_up_result_set
    from reactionnmr.ui.workbench import signal_links
    from reactionnmr.ui.workbench.lc_viewer import LCViewer
    from reactionnmr.ui.workbench.session import LCMS_ID, Session
    run = made_up_result_set.write(tmp_path, "sample", [{"rt": 2.0, "uv": 120., "ions": {"+": {163.1: 4e5}}},
                                                        {"rt": 3.5, "uv": 60., "ions": {"+": {276.3: 3e5}}}], gradient_back_min=5.2)
    session = Session(tmp_path / "made.rnmr")
    viewer = LCViewer(session)
    try:
        _import(session, run)
        viewer.show()
        wait_for(lambda: not viewer.busy() and len(viewer.rows) == 2)
        viewer.select_time(2.0)
        (_, link), = signal_links.extract_jumps("m/z 276.3")
        jump = signal_links.decode_jump(link)
        experiment_id, peak = signal_links.resolve_experiment(session, jump["kind"], jump["pos"])
        assert experiment_id == LCMS_ID
        session.jump_to_signal(experiment_id, peak)
        QApplication.processEvents()
        assert round(viewer.rows[viewer.table.currentRow()]["time"], 1) == 3.5
        picture, caption = signal_links.render_signal_preview(session, experiment_id, peak)
        assert picture is not None and caption.endswith("3.50 min")
    finally:
        viewer.close()
        session.close()


def test_a_peak_under_its_baseline_has_no_negative_share_of_the_area():
    from reactionnmr import lc_integration
    minutes = np.linspace(0, 6, 3601)
    trace = (100 * np.exp(-((minutes - 2.0) / .04) ** 2) + 40 * np.exp(-((minutes - 4.0) / .04) ** 2)
             - 30 * np.exp(-((minutes - 3.0) / .05) ** 2) + np.random.default_rng(0).normal(0, .05, minutes.size))
    drawn = lc_integration.integrate(lc_integration.automatic(minutes, trace), minutes, trace, 2.8, 3.2)   # over the dip
    found = lc_integration.peaks(minutes, trace, drawn)
    assert any(peak["area"] < 0 for peak in found) and sum(peak["area"] > 0 for peak in found) >= 2
    assert all(peak["share"] >= 0 for peak in found) and abs(sum(peak["share"] for peak in found) - 1) < 1e-9


def test_typed_masses_take_a_decimal_comma_where_the_computer_writes_one():
    from reactionnmr.ui.workbench.lc_viewer import typed_masses
    assert typed_masses("241,1", decimal_comma=True) == [241.1]
    assert typed_masses("241,1; 163,05 205", decimal_comma=True) == [241.1, 163.05, 205.]
    assert typed_masses("163.1, 205", decimal_comma=True) == [163.1, 205.]   # a comma before a space still separates
    assert typed_masses("163.1,205", decimal_comma=False) == [163.1, 205.] and typed_masses("241.1, 163", decimal_comma=False) == [241.1, 163.]


# ---- the start screen -----------------------------------------------------------------------------------------------

def test_moving_the_experiments_leaves_one_in_use_whole_where_it_is(tmp_path):
    import os

    from reactionnmr.store import Store
    from reactionnmr.ui.workbench import start_screen
    old, new = tmp_path / "old folder", tmp_path / "new folder"
    stores = {name: Store(old / f"{name}.rnmr") for name in ("Aldol", "Suzuki", "Wittig")}
    for store in stores.values():
        store.put("analysis", {"id": "a", "title": "made up"})
        store.write_artifact(os.urandom(50_000), ".bin")
    stores["Wittig"].close()
    stores["Suzuki"].close()

    def files(folder):
        return sorted(str(path.relative_to(folder)) for path in folder.rglob("*") if path.is_file())

    held = files(old / "Aldol.rnmr")
    paths = [old / f"{name}.rnmr" for name in stores]
    in_use = [old / "Suzuki.rnmr"] + ([] if sys.platform == "win32" else [old / "Aldol.rnmr"])   # Windows itself refuses an open one
    assert start_screen.move_experiments(paths, new, in_use) == (1, paths[:2])
    assert files(old / "Aldol.rnmr") == held and not (new / "Aldol.rnmr").exists()   # whole, in one place
    assert (old / "Suzuki.rnmr" / "analysis.sqlite").is_file() and not (new / "Suzuki.rnmr").exists()
    assert (new / "Wittig.rnmr" / "analysis.sqlite").is_file() and not (old / "Wittig.rnmr").exists()
    stores["Aldol"].put("note", {"id": "n", "text": "typed after the move"})   # the open experiment still works
    stores["Aldol"].close()
    assert start_screen.move_experiments(paths[:2], new) == (2, [])


# ---- the C-H table --------------------------------------------------------------------------------------------------

class _Listed:
    """A store that lists one HSQC's experiment and three compounds, for the C-H table."""
    revision = 1

    def list(self, kind, **filters):
        if kind == "experiment":
            return [{"id": "e1", "sample_id": "s1", "solvent": "CDCl3"}]
        if kind == "candidate":
            return [{"id": "c1", "smiles": "c1ccccc1", "name": "benzene", "included": True},
                    {"id": "c2", "smiles": "C1CCCCC1", "name": "cyclohexane", "included": True},
                    {"id": "c3", "smiles": "C1CCOC1", "name": "tetrahydrofuran", "included": True}]
        return []


def _hsqc(peaks):
    return {"spectra": [{"experiment_id": "e1", "kind": "HSQC", "isotopes": ["1H", "13C"], "peaks": [
        {"ppm": h, "ppm2": c, "text": f"{h:.2f} / {c:.1f} ({sign})", "assigned": [label]} for h, c, sign, label in peaks]}]}


def test_the_ch_table_reads_an_edited_hsqc_the_same_whichever_way_it_is_phased(monkeypatch):
    from reactionnmr import connectivity, signal_table
    monkeypatch.setattr(signal_table, "table", lambda store, sample_id: {})
    labels, said = {"c1": "C1", "c2": "C2", "c3": "C3"}, []
    for ch, ch2 in (("+", "-"), ("-", "+")):   # CH and CH3 up, as most maps are phased; then the same map the other way
        # benzene's CH, cyclohexane's CH2, and a CH-sign cross-peak credited to tetrahydrofuran, which has CH2 only
        packet = _hsqc([(7.36, 128.4, ch, "C1"), (1.43, 26.9, ch2, "C2"), (3.77, 67.0, ch, "C3")])
        found = connectivity.build(_Listed(), "s1", packet)
        assert found["signed"] and [row["kind"] for row in found["rows"]] == ["CH or CH3", "CH or CH3", "CH2"]
        said.append([(entry["label"], entry["row"]) for entry in connectivity.contradictions(_Listed(), found, packet, labels)])
    assert said == [[("C3", "H2")], [("C3", "H2")]]   # the one false claim, and no other, either way


def test_the_ch_table_names_no_kind_where_the_map_does_not_say_which_sign_is_ch(monkeypatch):
    from reactionnmr import connectivity, signal_table
    monkeypatch.setattr(signal_table, "table", lambda store, sample_id: {})
    plain = _hsqc([(3.77, 67.0, "+", "C3"), (1.43, 26.9, "-", "C2")])   # no aromatic cross-peak to read the phasing from
    found = connectivity.build(_Listed(), "s1", plain)
    assert not found["signed"] and [row["kind"] for row in found["rows"]] == ["C-H", "C-H"]
    assert connectivity.contradictions(_Listed(), found, plain, {"c2": "C2", "c3": "C3"}) == []
    lobe = _hsqc([(7.36, 128.4, "+", "C1"), (7.20, 129.0, "-", "C1"), (1.43, 26.9, "-", "C2")])   # a CH2-sign peak among the aromatic CH
    assert [row["kind"] for row in connectivity.build(_Listed(), "s1", lobe)["rows"]] == ["CH or CH3", "C-H", "CH2"]


# ---- 19F ranges -----------------------------------------------------------------------------------------------------

def test_the_reference_compound_of_the_19f_scale_lies_inside_the_range_of_its_type():
    from rdkit import Chem

    from reactionnmr import fluorine_types
    site, = fluorine_types.expected(Chem.MolFromSmiles("FC(Cl)(Cl)Cl"))   # CFCl3: 0 ppm by definition
    assert site["type"] == "CF on Cl" and site["range"]["low"] <= 0. <= site["range"]["high"]


# ---- updates --------------------------------------------------------------------------------------------------------

def test_a_release_candidate_is_earlier_than_its_final_version():
    from reactionnmr.ui.workbench import release
    assert release.newer("1.0.1", "1.0.1rc1") and not release.newer("1.0.1rc1", "1.0.1")
    assert release.newer("1.0.1rc2", "1.0.1rc1") and release.newer("1.0.1rc1", "1.0.1b3") and release.newer("1.0.1rc1", "1.0.0")
    assert release.newer("0.10", "0.9.3") and release.newer("1.0.0.post1", "1.0.0") and release.newer("v2", "1.9")
    assert not release.newer("1.0", "1.0.0") and not release.newer("1.0.0", "1.0") and not release.newer("no version", "1.0")


class _Replies:
    """A stand-in for GitHub's download addresses on 127.0.0.1: /403 and /404 answer with that status, /garbage with
    bytes that are no HTTP reply, and anything else with a file of 20 bytes."""

    def __enter__(self):
        import threading
        from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
        asked = self.asked = []

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_GET(self):
                asked.append(self.path)
                if "garbage" in self.path:
                    self.wfile.write(b"not http at all\r\n\r\n")
                elif self.path[1:4] in ("403", "404"):
                    self.send_response(int(self.path[1:4]))
                    self.end_headers()
                else:
                    self.send_response(200)
                    self.send_header("Content-Length", "20")
                    self.end_headers()
                    self.wfile.write(b"x" * 20)

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.address = f"http://127.0.0.1:{self.server.server_port}"
        return self

    def __exit__(self, *error):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(5)


def test_a_download_without_a_token_blames_no_access_file_and_a_file_larger_than_published_ends_in_a_sentence(tmp_path, monkeypatch):
    import threading

    import pytest

    from reactionnmr.ui.workbench import release, update
    monkeypatch.setattr(update, "updates", lambda: tmp_path / "updates")
    monkeypatch.setattr(release, "update_token", lambda: "")
    with _Replies() as github:
        for status in ("403", "404"):
            with pytest.raises(update.Problem) as said:
                update.download(f"{github.address}/{status}/kit.zip", tmp_path / status / "kit.zip", "0" * 64, 10, lambda done: None, threading.Event())
            assert said.value.sentence == update.NOT_THERE and "access" not in said.value.sentence
        cancel = threading.Event()
        timer = threading.Timer(20., cancel.set)   # only so that a download that never ends fails the test
        timer.start()
        del github.asked[:]
        try:
            with pytest.raises(update.Problem, match="differs from the one published"):
                update.download(f"{github.address}/big/kit.zip", tmp_path / "big" / "kit.zip", "0" * 64, 10, lambda done: None, cancel)
        finally:
            timer.cancel()
        assert len(github.asked) == 2 and not (tmp_path / "big" / "kit.zip.part").exists()


def test_a_reply_that_is_not_http_ends_check_now_in_a_sentence(tmp_path, monkeypatch):
    from reactionnmr.ui.workbench import release, update
    monkeypatch.setenv("SHIFT_HAPPENS_SETTINGS", str(tmp_path / "data"))
    monkeypatch.setattr(release, "update_token", lambda: "")
    monkeypatch.setattr(update, "kit_key", lambda: "windows")
    monkeypatch.setattr(release, "UPDATE_REPOSITORY", "garbage/repository")
    raised, found = [], []
    monkeypatch.setattr("threading.excepthook", lambda caught: raised.append(caught.exc_value))
    release.relay().found.connect(found.append)
    try:
        with _Replies() as github:
            monkeypatch.setattr(release, "GITHUB_WEB", github.address)
            release.check_in_background(force=True).join(10)
        wait_for(lambda: found or raised)
    finally:
        release.relay().found.disconnect(found.append)
    assert not raised and found == [{"error": "The check could not be made (BadStatusLine)."}]


def test_the_list_reads_an_experiment_kept_on_a_network_share(tmp_path, monkeypatch):
    import sqlite3
    from pathlib import Path

    from reactionnmr.store import Store
    asked = []
    connect = sqlite3.connect
    monkeypatch.setattr(experiments_menu.sqlite3, "connect", lambda address, **how: asked.append(address) or connect(address, **how))
    # SQLite takes what follows "file://" for a host and opens none but localhost: a share's name must not stand there
    with monkeypatch.context() as patch:
        patch.setattr(experiments_menu, "_changed_at", lambda path: 0.)   # no such share: only the address is looked at
        assert experiments_menu.summary(Path("//127.0.0.1/no share/Aldol.rnmr"))["name"] == "Aldol"
    assert asked == ["file:////127.0.0.1/no%20share/Aldol.rnmr/analysis.sqlite?mode=ro"]
    with Store(tmp_path / "Aldol.rnmr") as store:
        store.put("analysis", {"id": "a", "title": "Aldol, kept on a share"})
    shared = Path(f"//127.0.0.1/{tmp_path.drive[:1]}$") / tmp_path.relative_to(tmp_path.anchor) / "Aldol.rnmr"
    if tmp_path.drive and shared.exists():   # Windows, where a disk's own share can be read by its owner
        assert experiments_menu.summary(shared)["name"] == "Aldol, kept on a share"


# ---- ticks in the structure bank ------------------------------------------------------------------------------------

def test_a_tick_in_the_bank_redraws_the_scheme_strip_and_an_open_report(tmp_path):
    from reactionnmr.ui.workbench.report_view import ReportView
    from reactionnmr.ui.workbench.scheme_strip import SchemeStrip
    from reactionnmr.ui.workbench.session import Session
    session = Session.example(tmp_path)
    strip, view = SchemeStrip(session), ReportView(session)

    def on_the_page():
        return [item["id"] for item in (view.report or {"scheme": {"right": []}})["scheme"]["right"]]
    try:
        strip.show()
        view.show()
        wait_for(lambda: strip.shown_ids() and on_the_page() and not strip._soon.isActive() and not view._refresh_soon.isActive())
        gone = strip.shown_ids()[0]
        assert gone in on_the_page()
        session.set_shown(gone, False)   # what a tick in the bank calls
        # each redraws for the tick itself: some experiments announce another change seconds later, others none
        assert strip._soon.isActive() and view._refresh_soon.isActive()
        wait_for(lambda: gone not in strip.shown_ids() and gone not in on_the_page())
    finally:
        strip.close()
        view.close()
        session.close()


# ---- words on screen ------------------------------------------------------------------------------------------------

def _sentences(path):
    """Every string of a module that reads as words for people (it has a space) and is not a docstring: (line, text).
    The parts of an f-string count, which a scan of STRING tokens leaves out from Python 3.12 on."""
    import ast
    tree = ast.parse(path.read_text(encoding="utf-8"))
    documented = (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)
    docstrings = {id(node.body[0].value) for node in ast.walk(tree) if isinstance(node, documented) and node.body
                  and isinstance(node.body[0], ast.Expr) and isinstance(node.body[0].value, ast.Constant)}
    return [(node.lineno, node.value) for node in ast.walk(tree) if isinstance(node, ast.Constant) and isinstance(node.value, str)
            and " " in node.value and id(node) not in docstrings]


def _interface_modules():
    from pathlib import Path

    import reactionnmr
    root = Path(reactionnmr.__file__).parent
    return sorted((root / "ui").rglob("*.py")) + [root / name for name in (
        "html_export.py", "lcms.py", "lc_integration.py", "lc_table.py", "lcms_table.py", "batch.py", "connectivity.py", "result_scheme.py")]


def test_the_words_on_screen_are_spelled_the_american_way():
    british = re.compile(r"\b(\w*colour\w*|grey(?:ed|s|ish)?|centre[ds]?|\w*behaviour\w*|favour\w*|neighbour\w*|cancell\w+|labell\w+|modell\w+|"
                         r"judgement|artefact\w*|analys(?:e|ed|ing)|\w+(?:is|ys)ation|(?:ion|recogn|organ|normal|summar|character|minim|maxim|optim)is(?:e|ed|es|ing))\b", re.I)
    found = [f"{path.name}:{line} {match.group(0)}" for path in _interface_modules() for line, text in _sentences(path)
             for match in british.finditer(text)]
    assert found == []


def test_a_sentence_that_asks_for_a_key_sends_the_chemist_to_the_entry_that_stores_one():
    from reactionnmr.ui.workbench import consult_widgets, detailed_view, next_steps
    where = '"Key and what is sent…", in the menu of the API key / Copy and paste button'   # the route button, its last entry
    assert where == consult_widgets.WHERE_KEY and where in detailed_view.NO_KEY_TIP and where in next_steps.TURN_ON
    nowhere = re.compile(r'Options, LLM consultation|consultation menu|"Consultation" menu')   # places the window does not have
    assert [f"{path.name}:{line}" for path in _interface_modules() for line, text in _sentences(path) if nowhere.search(text)] == []


def test_the_interface_calls_the_model_the_llm_and_the_full_analysis_by_its_name():
    """A key may be for any of several services, so no sentence says Claude reads or judges; Claude is named only as
    a model a key can use, and in the word an older batch stored."""
    said = re.compile(r"\bClaude\b(?! Opus|, GPT|'s reading)|\b(?:or|the|an) Analysis\b")
    stored = ("suggested by the Analysis",)   # an origin as experiments keep it, shown as "suggested by the full analysis"
    assert [f"{path.name}:{line}" for path in _interface_modules() for line, text in _sentences(path)
            if text not in stored and said.search(text)] == []


def test_the_typical_cost_and_time_of_an_analysis_are_the_same_wherever_they_are_said():
    from reactionnmr.ui.workbench import consult_widgets, detailed_view, window
    for text in (window.QUICK_TIP, " ".join(consult_widgets.HOW_TO_GET_A_KEY.split())):
        assert "about 40 cents" in text and "2 to 3 minutes a sample" in text
    for text in (detailed_view.TIP, detailed_view.HOW_LONG):
        assert "about US$5 to 6" in text and "11 to 21 minutes" in text and "a sample" in text
    other = re.compile(r"14 to 27 cents|12 to 20 min|12–20 min|\$5–8|little or no model cost|test crudes")
    assert [f"{path.name}:{line}" for path in _interface_modules() for line, text in _sentences(path) if other.search(text)] == []


def test_the_sentences_on_what_is_sent_name_the_pictures_of_the_spectra():
    from reactionnmr.ui.workbench import consult_widgets
    assert "pictures of the spectra" in consult_widgets.SENT and "pictures of the spectra" in consult_widgets.BY_HAND
    assert consult_widgets.SENT in consult_widgets.ROUTES_TEXT and consult_widgets.BY_HAND in consult_widgets.ROUTES_TEXT


def test_a_group_drawn_with_charges_does_not_join_the_molecules_of_a_drawing():
    from rdkit import Chem
    from rdkit.Chem import AllChem

    from reactionnmr.ui.workbench.structure_editor import read_drawn

    def drawn(smiles):
        mol = Chem.MolFromSmiles(smiles)
        AllChem.Compute2DCoords(mol)
        return Chem.MolToMolBlock(mol)

    def formulas(smiles):
        return sorted(item["formula"] for item in read_drawn(drawn(smiles)))

    assert formulas("O=[N+]([O-])c1ccccc1.CCO") == ["C2H6O", "C6H5NO2"]          # a nitro group: its charges cancel
    assert formulas("C[C@H]([NH3+])C(=O)[O-].CCO") == ["C2H6O", "C3H7NO2"]       # a zwitterion
    assert formulas("CC(=O)[O-].[Na+].CCO") == ["C2H3NaO2", "C2H6O"]             # the ions of a salt stay one structure
    salt = drawn("CC(=O)[O-].[Na+]")
    assert [item["text"] for item in read_drawn(salt)] == [salt]                 # alone, with the chemist's own drawing
    beside = next(item for item in read_drawn(drawn("CC(=O)[O-].[Na+].CCO")) if item["formula"] == "C2H3NaO2")
    places = Chem.MolFromMolBlock(beside["molblock"]).GetConformer().GetPositions()
    assert len({tuple(place.round(2)) for place in places}) == len(places) == 5  # each ion where it was drawn
