"""The Overview's mass balance and open signals (``flask_panel``) on the shipped Mitsunobu
example and a made-up LC-MS run: on which basis, the balance per input, how much is explained, what is open, and the
way to each."""
import os
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import time

import pytest
from PySide6.QtWidgets import QApplication

import made_up_result_set
from reactionnmr import composition, detailed, tubes
from reactionnmr.example import example_path
from reactionnmr.store import Store
from reactionnmr.ui.theme import COLORS, apply_theme
from reactionnmr.ui.workbench.flask_panel import FlaskPanel, balance_rows
from reactionnmr.ui.workbench.nmr_viewer import NMRViewer
from reactionnmr.ui.workbench.session import Session


@pytest.fixture(scope="module")
def app():
    app = QApplication.instance() or QApplication([])
    apply_theme(app)
    return app


def wait(app, done, seconds=60):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        app.processEvents()
        if done():
            return
        time.sleep(.01)
    raise AssertionError("waited too long")


@pytest.fixture
def mitsunobu(app, tmp_path):
    """The shipped Mitsunobu example as the app alone analyzed it: its saved full analysis and consultation taken out,
    its amounts measured as Analyze measures them (it ships without)."""
    path = example_path(tmp_path / "mitsunobu")
    with Store(path) as store:
        for kind in (detailed.KIND, "consultation"):
            for record in store.list(kind):
                store.delete(kind, record["id"])
    session = Session(path)
    tubes.compute(session.store, session._screen(session.controller.analysis["sample_id"]))
    session._changed("results", keep="amounts")
    yield session
    session.close()


def test_next_open_signal_steps_through_what_is_open(app, mitsunobu):
    panel, viewer = FlaskPanel(mitsunobu), NMRViewer(mitsunobu)
    for widget in (panel, viewer):
        widget.resize(800, 600)
        widget.show()
    proton = next(item for item in mitsunobu.experiments() if item["dimension"] == 1)
    mitsunobu.select_spectrum(proton["id"])
    wait(app, lambda: (panel.found or {}).get("open_signals") is not None and not viewer.busy())
    assert panel.basis.text() == "Amounts " + panel.found["basis"]["short"] and "90 %" in panel.shares.text()
    first, second = (item["signal"]["ppm"] for item in panel.found["open_signals"][:2])
    assert f'>1H {first:.2f} ppm</a>' in panel.open_line.text()
    panel.next_open.click()                                        # the first open signal, selected in its spectrum
    wait(app, lambda: viewer.selected is not None)
    assert viewer.selected[0] == proton["id"] and viewer.selected[1]["ppm"] == pytest.approx(first, abs=.01)
    panel.next_open.click()                                        # then the next
    wait(app, lambda: abs(viewer.selected[1]["ppm"] - second) <= .01)
    wait(app, lambda: viewer.open_button.isVisibleTo(viewer))      # "Only open" offered on an analyzed spectrum (owners read on a worker)
    mitsunobu.clear_selection()
    viewer.canvas.view.fit()
    wait(app, lambda: not viewer.busy())

    def inks():
        return {item.opts["pen"].color().name().upper() for item in viewer._owner_items if hasattr(item, "owners")}
    wait(app, lambda: len(inks()) >= 3)
    # artifacts and the ticked compounds; an open signal's red is drawn only with "Only open"
    assert COLORS["grey_200"].upper() in inks() and COLORS["red"].upper() not in inks() and len(inks()) >= 3
    viewer.open_button.click()                                     # only what no one explains, and no compound's markers
    assert inks() == {COLORS["red"].upper()} and not [mark for mark in viewer.marks if mark["kind"] in ("assignment", "predicted")]
    assert not viewer._ratio_regions                               # nor the integrals behind the ratios
    panel.close()
    viewer.close()


def test_before_an_analysis_the_panel_says_how_to_fill_it(app, tmp_path):
    session = Session(tmp_path / "empty.rnmr")
    try:
        panel = FlaskPanel(session)
        panel.show()
        assert session.composition() is None and panel.waiting.text().startswith("Analyze to see the mass balance")
        assert panel.waiting.isVisibleTo(panel) and not panel.table.isVisibleTo(panel)
    finally:
        session.close()


def test_the_uv_area_explained_and_the_open_components_come_from_the_lc_ms_run(tmp_path):
    """A made-up run: the aldehyde's mass is seen on its UV peak, a second UV peak has a mass no listed compound has."""
    from test_workbench_lc_viewer import ALDEHYDE, ions_of
    run = made_up_result_set.write(tmp_path, "crude", [
        {"rt": 1.35, "uv": 60., "uv_210": 60., "uv_max": 248., "ions": ions_of(ALDEHYDE, {"[M+H]+": 4e5, "[M+Na]+": 1e5})},
        {"rt": 2.6, "uv": 20., "uv_210": 20., "uv_max": 260., "ions": {"+": {277.1: 3e5, 299.1: 8e4}}}])
    session = Session(tmp_path / "lc.rnmr")
    try:
        session.controller.add_structure(ALDEHYDE, "Benzaldehyde")
        session.controller.import_path(run)
        rows = [dict(row, role="") for row in session.structures()]
        found = composition._lcms(session.store, session.controller.analysis["sample_id"], rows)
        aldehyde = found["places"][rows[0]["id"]]
        assert aldehyde["minutes"] == pytest.approx(1.35, abs=.02) and aldehyde["uv_share"] == pytest.approx(.75, abs=.03)
        assert found["explained_uv"] == pytest.approx(.75, abs=.03)
        assert [round(part["minutes"], 1) for part in found["open"]] == [2.6] and found["open"][0]["mass"] == pytest.approx(276.1, abs=.2)
    finally:
        session.close()


def test_a_vial_opened_from_the_screen_map_shows_its_compound(app, tmp_path):
    """A click on the screen map lands in the workbench: the experiment opens with the compound selected and shown in the flask."""
    from reactionnmr.ui.workbench import window as frame
    path = example_path(tmp_path / "mitsunobu")
    window = frame.Workbench()
    try:
        window.resize(1400, 900)
        window.show()
        window.open_at(str(path), {"smiles": "OC(C)CCc1ccccc1"})          # the alcohol, drawn here in another order
        wait(app, lambda: window.session is not None and window.session.selected_structure())
        chosen = next(row for row in window.session.structures() if row["id"] == window.session.selected_structure())
        assert chosen["name"] == "4-phenylbutan-2-ol"
        wait(app, lambda: window.bench.docks["structures"].isVisible())         # no tabs: open is in view
    finally:
        window.close()


def test_the_scheme_check_leads_the_panel_and_the_report_and_the_balance_is_said_per_group(app, mitsunobu, monkeypatch):
    """tubes.scheme_check and tubes.balance, as the flask shows them. The Mitsunobu example matches its
    scheme and has no standard, so both are stood in for here."""
    from reactionnmr.ui.workbench import report_document
    assert mitsunobu.composition()["scheme_check"] == "" and mitsunobu.composition()["balance"] == []   # as the example is
    said = "The tube does not match the scheme: no group of the alcohol is found, and 80 % of the 1H signal is open."
    groups = [{"group": "aryl", "share": .61, "flag": "short", "sentence": "Aryl groups: 0.61 per standard in solution against "
               "1.00 in the before tube (61 %); the rest is not in solution or not found."}]
    monkeypatch.setattr(composition, "scheme_check", lambda store, timepoint: said)
    monkeypatch.setattr(composition, "balance", lambda store, timepoint, screen=None: groups)
    mitsunobu._changed("results")
    panel = FlaskPanel(mitsunobu)
    panel.show()
    wait(app, lambda: panel.found is not None)
    assert panel.check.isVisibleTo(panel) and panel.check.text() == said
    assert "Balance per group: aryl 61 % short" in panel.shares.text() and groups[0]["sentence"] in panel.shares.toolTip()
    short = report_document.html(report_document.collect(mitsunobu), mitsunobu.spectrum, report_document.page_width())
    assert short.index(said) < short.index("<b>In the flask:</b>")                     # the short report: one line under the check
    full = report_document.html(report_document.collect(mitsunobu, full=True), mitsunobu.spectrum, report_document.page_width())
    assert full.index(said) < full.index("<h3>In the flask</h3>") and groups[0]["sentence"] in full   # Full details: the table
    panel.close()


def test_amounts_say_their_basis_and_flags_forms_fold_into_their_compound_and_fragments_and_steps_are_shown(app, mitsunobu):
    """The amounts as the flask shows them, from what the analysis saves: an amount by
    NMR with its signals and spread, mmol and percent from the conditions, a UV estimate calibrated on another compound,
    a compound's form summed into its row, a fragment built from open signals, a mechanism's steps."""
    store = mitsunobu.store
    rows = {row["name"]: row for row in mitsunobu.structures()}
    amide, tppo, imidate = rows["N-alkyl N-tosyl amide"], rows["Phosphine oxide"], rows["O-propyl N-tosyl cyclobutanecarboximidate"]
    from reactionnmr.evidence import families
    parent = families([store.get("candidate", amide["id"])])[amide["id"]]   # the amide's family key: its SMILES
    store.put("candidate", dict(store.get("candidate", imidate["id"]), form_of=parent, note="an imidate"))   # stood in as a form
    store.put("candidate", dict(store.get("candidate", tppo["id"]), steps=["The phosphine adds to the azo ester.", "The alkoxyphosphonium falls apart."]))
    reaction = (store.list("reaction") or [{}])[-1]
    store.put("reaction", dict(reaction, conditions="0.05 mmol of each substrate; N-alkyl N-tosyl amide (0.05 mmol) as internal standard"))
    store.put(composition.FRAGMENT, {"id": "f1", "sample_id": mitsunobu.selected_timepoint(), "text": "n-propyl on a hydrogen-free carbon",
                                     "per_standard": .42, "signals": [{"experiment_id": mitsunobu.experiments()[0]["id"], "ppm": 0.9, "ppm2": None},
                                                                      {"experiment_id": mitsunobu.experiments()[0]["id"], "ppm": 1.6, "ppm2": None}]})
    tubes_now = (mitsunobu._amounts() or {}).get("tubes", [])
    for tube in tubes_now:                                             # what H1 and H2 write beside the measured rows
        measured = tube.get("measured", {}).get("rows", [])
        for row in measured:
            if row["id"] == tppo["id"]:
                row["flags"] = ["fit and integral disagree by 30 %"]
    found = composition.build(store, mitsunobu.structures(), mitsunobu.selected_timepoint(), amide["id"],
                              {}, tubes_now)
    by_name = {row["name"]: row for row in found["rows"]}
    assert imidate["name"] not in by_name                              # folded into its parent's row
    product = by_name["N-alkyl N-tosyl amide"]
    # the imidate has an NMR amount of its own, which is summed with the amide's
    form_amount = next(row["amount"] for tube in tubes_now for row in tube.get("measured", {}).get("rows", []) if row["id"] == imidate["id"])
    assert [form["name"] for form in product["forms"]] == [imidate["name"]] and product["amount"] == pytest.approx(1. + form_amount)
    assert product["how"] == "summed over its forms" and product["mmol"] == pytest.approx((1. + form_amount) * .05)
    assert product["percent"] == pytest.approx(100. * (1. + form_amount))
    oxide = by_name["Phosphine oxide"]
    assert oxide["how"].startswith("by NMR (") and "fit and integral disagree by 30 %" in oxide["flags"]
    assert oxide["percent"] > 100 and any("more than was put in" in flag for flag in oxide["flags"])
    assert oxide["steps"] == ["The phosphine adds to the azo ester.", "The alkoxyphosphonium falls apart."]
    # an NMR yield only where the chemist stated the standard with its amount and the starting material's
    assert found["assumption"] == ("NMR yields are against N-sulfinyl-p-toluenesulfonamide (0.05 mmol), with N-alkyl N-tosyl amide at "
                                   "0.05 mmol, as the conditions state.")
    assert oxide["percent_words"] == f"{oxide['percent']:.0f} % NMR yield"
    stated = composition.nmr_yield(store, "N-alkyl N-tosyl amide")
    assert stated["percent"] == pytest.approx(100.) and stated["mmol"] == .05
    # of something put in, the percent is of its own charge and reads as what is left; with no charge stated, no percent
    assert composition.yield_words(.382, stated, "CC(O)CCc1ccccc1") == (pytest.approx(38.2), "38 % left")
    assert composition.yield_words(.618, stated, "CCO") == (pytest.approx(61.8), "62 % NMR yield")
    assert composition.yield_words(.5, dict(stated, inputs={"CCO": None}), "CCO") == (None, "")
    store.put("reaction", dict(reaction, conditions="N-alkyl N-tosyl amide (0.5 equiv) as internal standard"))   # in equivalents of the starting material
    assert composition.nmr_yield(store, "N-alkyl N-tosyl amide")["percent"] == pytest.approx(50.)
    store.put("reaction", dict(reaction, conditions="N-alkyl N-tosyl amide (0.05 mmol) as internal standard"))   # no starting material's amount: mmol, no yield
    alone = composition.nmr_yield(store, "N-alkyl N-tosyl amide")
    assert alone["percent"] is None and alone["sentence"].endswith("An NMR yield also needs the starting material's amount in mmol in the conditions.")
    store.put("reaction", dict(reaction, conditions="rt, 2 h"))
    assert composition.nmr_yield(store, "N-alkyl N-tosyl amide") is None
    built = [fragment["text"] for fragment in found["fragments"]]   # beside the fragments the app built from the example's own signals
    assert "n-propyl on a hydrogen-free carbon" in built
    assert f"{len(built)} fragments built from them" in composition.summary_line(dict(found, open_signals=[]))
    mitsunobu._changed("structures")                                      # the panel: the form under its parent, the fragment selectable
    panel = FlaskPanel(mitsunobu)
    panel.show()
    wait(app, lambda: panel.found is not None and any(fragment["id"] == "f1" for fragment in panel.found["fragments"]))
    assert '>n-propyl on a hydrogen-free carbon</a>' in panel.fragments.text() and panel.fragments.isVisibleTo(panel)
    focused = []
    mitsunobu.focused.connect(focused.append)
    panel.fragments.linkActivated.emit(str([fragment["text"] for fragment in panel.found["fragments"]].index("n-propyl on a hydrogen-free carbon")))
    assert focused == [{mitsunobu.experiments()[0]["id"]: [[.9, 1.6]]}]
    panel.close()


def test_the_mass_balance_is_a_table_with_what_does_not_close_first():
    """A table or comment on the mass balance stands in the overview section."""
    unit = {"name": "mesitylene"}
    ledger = {"unit": unit, "inputs": [
        {"name": "aldehyde", "role": "substrate", "status": "closes", "basis": "mmol", "found": .19, "expected": .2, "counted": [1]},
        {"name": "ylide", "role": "reagent", "status": "short", "basis": "mmol", "found": .1, "expected": .3, "shortfall": .2, "counted": [1]},
        {"name": "mesitylene", "role": "standard", "status": "closes", "basis": "mmol", "found": .05, "expected": .05, "counted": [1]}]}
    rows = balance_rows(ledger)
    assert [row["name"] for row in rows] == ["ylide", "aldehyde"]          # the standard is no input; what is open first
    assert rows[0] == {"name": "ylide", "charged": "0.3 mmol", "found": "0.1 mmol", "short": "0.2 mmol", "note": "does not close",
                       "open": True, "sentence": "ylide: 0.1 of 0.3 mmol, 0.2 unaccounted for"}
    assert rows[1]["note"] == "closes" and not rows[1]["open"] and balance_rows(None) == []
    # a starting material the analysis found but could not measure: not "none found" beside its card's "Found"
    ledger["inputs"][0].update(smiles="O=Cc1ccccc1", status="not found", found=None)
    ledger["inputs"].append({"name": "base", "role": "reagent", "status": "no structure", "basis": "equiv", "found": None,
                             "expected": 1., "counted": [], "smiles": ""})
    rows = {row["name"]: row for row in balance_rows(ledger, {"O=Cc1ccccc1"})}   # as the panel gives it: canonical
    assert (rows["aldehyde"]["found"], rows["aldehyde"]["open"]) == ("seen, no amount", False)
    assert (rows["base"]["found"], rows["base"]["note"]) == ("\u2013", "not followed: no structure")
    ledger["inputs"][0]["status"] = "seen, no amount"   # as the balance now keeps it: the table needs no seen set
    assert {row["name"]: row["found"] for row in balance_rows(ledger)}["aldehyde"] == "seen, no amount"


def test_the_balance_takes_claude_s_word_where_claude_judged_as_the_cards_do(mitsunobu):
    """The balance read the spectra-only word: a compound the Analysis called absent stood counted in it,
    beside its card's Not found. Claude's word leads it now, the Analysis's over a Quick analysis's,
    and a balance made before the Claude run is made again when the flask is read."""
    from reactionnmr import flask_balance
    store, own = mitsunobu.store, mitsunobu.controller.analysis["sample_id"]
    flask_balance.compute(store, own)
    oxide = next(row["id"] for row in mitsunobu.structures() if row["name"] == "Phosphine oxide")

    def entry():   # the phosphine put in, which the balance counts by its oxide
        return next(item for item in flask_balance.read(store, own)["inputs"] if item["name"] == "triphenylphosphine")
    measured = entry()["found"]
    assert mitsunobu.result(oxide)["state"] == "found" and [item["id"] for item in entry()["counted"]] == [oxide]   # the spectra alone: found and counted
    with mitsunobu.controller.lock, store.transaction():
        store.put("consultation", {"id": "look", "created_at": "2099-01-01T00:00:00", "judged": [
            {"candidate_id": oxide, "label": "C1", "word": "Not found", "amount": None, "why": "no ortho multiplet", "not_its_own": []}]})
    mitsunobu._changed("results")
    assert flask_balance.read(store, own)["claude"] != flask_balance.claude_mark(store)   # made before the reply
    mitsunobu.composition()                       # reading the flask makes it again, on the session's worker
    mitsunobu._readers.submit(lambda: None).result()
    QApplication.processEvents()
    assert mitsunobu.result(oxide)["state"] == "not_found"
    assert (entry()["found"], entry()["counted"]) == (None, [])   # the card's Not found, and nothing counted
    assert mitsunobu.composition()["ledger"]["claude"] == flask_balance.claude_mark(store)
    report = {"summary": "", "ledger": [], "compounds": [{"name": "triphenylphosphine oxide", "smiles": detailed._canonical("O=P(c1ccccc1)(c1ccccc1)c1ccccc1"),
                                                         "role": "reagent or its by-product", "amount": "0.70", "amount_basis": "", "confidence": "certain",
                                                         "reason": "", "forms_by": "", "evidence": []}]}
    with mitsunobu.controller.lock, store.transaction():
        store.put(detailed.KIND, {"id": "run", "created_at": "2099-01-02T00:00:00", "report": report, "by_candidate": {}, "added": []})
    assert flask_balance.claude_states(store)[oxide] == "found"   # the Analysis's word over the Quick analysis's
    flask_balance.compute(store, own)
    assert entry()["found"] == pytest.approx(measured)   # counted again, by the same amount: no amount changes


def test_an_nmr_amount_says_the_hydrogens_each_of_its_signals_was_counted_as():
    """Shown with the amount: a signal counted as too few hydrogens (the photodimer's 8 H as 1 H) can be seen."""
    from reactionnmr import composition
    measured = {"signals": [{"observed_ppm": 6.948, "hydrogens": 8., "amount": 1.01, "used": True},
                            {"observed_ppm": 4.566, "hydrogens": 4., "amount": .55, "used": False},
                            {"observed_ppm": None, "hydrogens": 2., "amount": None, "used": False}]}   # not located: no line
    assert composition.signals_how(measured) == ("Signal by signal (hydrogens counted, amount each gives): "
                                                 "6.95 ppm as 8 H: 1.01; 4.57 ppm as 4 H: 0.55, not used.")
    assert composition.signals_how({}) == ""
