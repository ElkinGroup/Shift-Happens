"""The language-model modes: what the Quick analysis question holds, what a tool counts, what a failed or partial
reply leaves behind, and what the cost ledger records. No network: every reply is a stand-in."""
import json
import struct

import numpy as np
import pytest

from reactionnmr import analysis_helper, consult, consult_tools, quick_view
from reactionnmr.analysis import AnalysisController
from reactionnmr.example import unpack_example
from reactionnmr.store import Store


def _map_text(values, first, second):
    text = []
    quick_view._two_d(values, first, second, "S1", "HSQC", ["1H", "13C"], " (CDCl3)", text, [], 0)
    return text


def _noisy(rows, columns):
    """A map of noise of spread about 1 that is the same on every computer, and its two grids of indices."""
    i, j = np.meshgrid(np.arange(float(rows)), np.arange(float(columns)), indexing="ij")
    return np.sin(12.9898 * i + 78.233 * j) + np.cos(4.1414 * i - 1.7321 * j), i, j


def test_the_table_of_an_ordinary_map_is_unchanged():
    values, i, j = _noisy(48, 40)
    for row, column, height in ((10, 8, 400.), (30, 25, -250.), (40, 12, 90.)):
        values += height * np.exp(-((i - row) ** 2 + (j - column) ** 2) / 2.)

    assert "\n".join(_map_text(values, np.linspace(9., 1., 48), np.linspace(160., 10., 40))) == (
        "=== S1: HSQC, two-dimensional; axes 1H and 13C (CDCl3). Noise = 1. ===\n"
        "Local maxima over 8x noise (1H ppm, 13C ppm, sign, height over noise), sorted by 1H:\n"
        "7.298  129.23  +  324\n"
        "3.894  63.85  -  160\n"
        "2.191  113.85  +  68\n")


def test_a_map_that_is_mostly_exact_zeros_takes_its_noise_from_the_points_that_hold_a_value():
    """A sparse reconstruction stored in whole steps: nine points in ten are exactly 0, most of the rest one step."""
    step = 2.5e8
    values = np.zeros((300, 300))
    values[::3, ::4] = step * np.where(np.add.outer(np.arange(100), np.arange(75)) % 2, 1., -1.)
    for row, column, height in ((40, 60, 9000.), (150, 200, -700.), (250, 31, 55.)):
        values[row, column] = height * step

    text = _map_text(values, np.linspace(10., 0., 300), np.linspace(200., 0., 300))

    assert text[1].startswith("Local maxima over 8x noise (")
    assert [line.split()[2:] for line in text[2:-1]] == [["+", "6070"], ["-", "472"], ["+", "37"]]


def test_no_map_lists_more_than_the_most_peaks_a_table_holds():
    """700 signals over a thousand million times the noise: no level the search reaches leaves 600, so the 600
    tallest are kept."""
    values, _i, _j = _noisy(200, 200)
    places = [(row, column) for row in range(3, 200, 6) for column in range(3, 200, 6)][:700]
    for count, (row, column) in enumerate(places):
        values[row, column] = 1e9 if count < 100 else 1e12
    first, second = np.linspace(10., 0., 200), np.linspace(200., 0., 200)

    text = _map_text(values, first, second)

    assert text[1].startswith(f"The {quick_view.MAX_2D_PEAKS} tallest of 700 local maxima over ")
    assert {tuple(line.split()[:2]) for line in text[2:-1]} == {
        (f"{first[row]:.3f}", f"{second[column]:.2f}") for row, column in places[100:]}


def _predicted(smiles, shifts):
    """A prediction as the predictor answers: its own molecule with hydrogens (ids "a<n>", a hydrogen
    "a<parent>:generated-H-<n>") and shifts by heavy-atom index of ``smiles``: {"1H": {index: ppm}, "13C": ...}."""
    from rdkit import Chem
    mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
    ids = [f"a{atom.GetIdx()}" if atom.GetAtomicNum() != 1 else f"a{atom.GetNeighbors()[0].GetIdx()}:generated-H-{atom.GetIdx()}"
           for atom in mol.GetAtoms()]
    hydrogens = {index: [name for name in ids if name.startswith(f"a{index}:")] for index in shifts["1H"]}
    return {"molecule": {"id": smiles, "molblock": Chem.MolToMolBlock(mol), "atom_ids": ids},
            "source": {"bundle": {"resonances": {
                "1H": [{"shift_ppm": ppm, "atom_ids": [name]} for index, ppm in shifts["1H"].items() for name in hydrogens[index]],
                "13C": [{"shift_ppm": ppm, "atom_ids": [f"a{index}"]} for index, ppm in shifts["13C"].items()]}}}}


def test_assign_counts_the_hmbc_carbons_two_and_three_bonds_from_a_position_s_hydrogens(tmp_path, monkeypatch):
    """Ethyl acetate with the four long-range correlations it shows: acetyl CH3 to C=O (two bonds), OCH2 to C=O
    (three), OCH2 to its CH3 (two) and that CH3 to OCH2 (two). Every one is expected and counted; the acetyl CH3 is
    four bonds from the OCH2 carbon and expects none there."""
    ethyl_acetate = "CCOC(C)=O"   # atoms: 0 CH3, 1 OCH2, 2 O, 3 C=O, 4 acetyl CH3, 5 =O
    entry = _predicted(ethyl_acetate, {"1H": {0: 1.26, 1: 4.12, 4: 2.05}, "13C": {0: 14.2, 1: 60.5, 3: 171.0, 4: 21.0}})
    monkeypatch.setattr(consult, "_predictor", lambda: lambda smiles, solvent: {"predicted": {smiles[0]: entry}})

    def peaks(*pairs):
        return [{"ppm": h, "ppm2": c} for h, c in pairs]
    spectra = [{"label": "S2", "kind": "HSQC", "timepoint": "T1", "solvent": "chloroform", "peaks": peaks((4.12, 60.5), (2.05, 21.0), (1.26, 14.2))},
               {"label": "S3", "kind": "HMBC", "timepoint": "T1", "solvent": "chloroform",
                "peaks": peaks((2.05, 171.0), (4.12, 171.0), (4.12, 14.2), (1.26, 60.5))}]
    monkeypatch.setattr(consult_tools, "_analyzed_spectra", lambda store, data: spectra)
    with Store(tmp_path / "empty.rnmr") as store:
        said = consult_tools.assign(store, {"spectra": spectra}, ethyl_acetate).splitlines()

    assert "C1 C (bonded to C3, O): predicted 13C 171.0" in said and "    171.0 (HMBC only): HMBC from 2/2: C3 2.05, C2 4.12" in said
    assert "    HSQC 4.120 / 60.5: HMBC 2/2: C1 171.0, C4 14.2; no COSY" in said   # OCH2: its CH3 and the carbonyl
    assert "    HSQC 2.050 / 21.0: HMBC 1/1: C1 171.0" in said                     # acetyl CH3: the carbonyl alone
    assert "    HSQC 1.260 / 14.2: HMBC 1/1: C2 60.5; no COSY" in said             # CH3: the OCH2 carbon alone


def test_the_lines_fitted_to_a_window_hold_the_area_of_a_doublet_on_a_flat_baseline(tmp_path, monkeypatch):
    """A doublet of two 1.2 Hz Lorentzian lines 7 Hz apart, 1,000 times the noise, alone on a flat baseline: each
    fitted line holds its line's area, and the two together what integrate gives the window."""
    mhz, half_hz, height = 400., .6, 1000.
    x = np.linspace(0., 10., 65536)
    y = sum(height / (1 + ((x - (5. + side * 3.5 / mhz)) / (half_hz / mhz)) ** 2) for side in (-1, 1))
    np.save(tmp_path / "S1.x.npy", x)
    np.save(tmp_path / "S1.npy", y + np.random.default_rng(0).normal(0., 1., x.size))
    (tmp_path / "spectra.json").write_text(json.dumps({"spectra": [{
        "label": "S1", "kind": "1H", "isotopes": ["1H"], "timepoint": "T1", "role": "reaction", "frequency_mhz": mhz, "noise": 1.}]}),
        encoding="utf-8")
    monkeypatch.setattr(analysis_helper, "FOLDER", tmp_path)
    analysis_helper._json.cache_clear()

    for low, high in ((4.95, 5.05), (4.8, 5.2)):
        lines = analysis_helper.fit_lines("S1", low, high)
        assert [line["area"] for line in lines] == pytest.approx([np.pi * half_hz / mhz * height] * 2, rel=.03)
        assert [line["width_hz"] for line in lines] == pytest.approx([2 * half_hz] * 2, rel=.03)
        assert sum(line["area"] for line in lines) == pytest.approx(analysis_helper.integrate("S1", [(4.9, 5.1)])[0]["area"], rel=.05)


def test_the_cost_said_before_a_quick_analysis_is_that_of_the_question_it_sends(tmp_path):
    """The estimate prices the Quick analysis's own question and the pictures it goes with."""
    folder = unpack_example(tmp_path / "tarragon.rnmr", "tarragon")
    said = consult.analysis_estimate(folder)
    with Store(folder) as store:
        made = consult.quick_prepare(AnalysisController(store))
    text = consult.estimate(made["text"], "second look", consult.QUICK_MODEL)
    pictures = consult._picture_tokens(made["images"])
    assert len(made["images"]) > 1 and pictures > 1000 * len(made["images"])
    assert said["input_tokens"] == tuple(tokens + pictures for tokens in text["input_tokens"])
    for end, bound in enumerate(("low", "high")):
        assert said[bound] == pytest.approx(consult.price(said["input_tokens"][end], text["output_tokens"][end], consult.QUICK_MODEL))
    assert said["words"] == consult.money_range(said["low"], said["high"]) and said["words"] in said["basis"]
    # a picture of 1210 x 880 pixels is 44 x 32 squares of 28 pixels
    header = b"\x89PNG\r\n\x1a\n" + struct.pack(">I", 13) + b"IHDR" + struct.pack(">II", 1210, 880)
    assert consult._picture_tokens([{"bytes": header}]) == 44 * 32


def test_the_ledger_prices_cached_tokens_and_gives_a_model_without_prices_no_cost(tmp_path):
    # a question's cached input, under the names a consultation's outcome gives it
    asked = {"request_id": "r", "input_tokens": 1000, "output_tokens": 1000, "model": "gpt-6.2-astra", "cache_write": 0, "cache_read": 99000}
    assert consult._record_cost(asked, "question", "signal question") == pytest.approx(consult.price(1000, 1000, "gpt-6.2-astra", 0, 99000))
    assert consult.price(1000, 1000, "gpt-6.2-astra", 0, 99000) > consult.price(1000, 1000, "gpt-6.2-astra")
    # a model the app has no prices for: the call is on the ledger with no cost, whatever its run summed up
    assert consult.price(1000, 1000, "grok-4.7") is None
    assert consult._record_cost({"request_id": "r", "input_tokens": 1000, "output_tokens": 1000, "model": "grok-4.7", "dollars": 0.}, "", "chat") is None
    spent = consult.spent()
    assert spent["calls"] == 2 and spent["unknown"] == 1 and spent["words"].endswith("(1 without a known cost)")
    # and a Quick analysis that such a model answered has no cost on its record
    with Store(unpack_example(tmp_path / "tarragon.rnmr", "tarragon")) as store:
        label = consult.packet(store)["listed"][0]["label"]
        reply = json.dumps({"findings": "f", "unit": label, "compounds": [{"label": label, "word": "Likely", "amount": 1., "why": "w"}]})
        call = {"status": "answered", "text": reply, "input_tokens": 200000, "output_tokens": 8000, "model": "grok-4.7", "seconds": 60.}
        assert consult.quick_apply(AnalysisController(store), reply, calls=[call])["dollars"] is None
        assert store.list("consultation")[-1]["cost"] is None
    assert consult.spent()["unknown"] == 2


def test_a_kept_prediction_is_recorded_under_the_predictor_that_made_it(tmp_path):
    from concurrent.futures import Future
    entry = {"source": {"bundle": {"resonances": {"1H": [{"shift_ppm": 2.3, "atom_ids": ["a"]}]}}}}
    with Store(unpack_example(tmp_path / "tarragon.rnmr", "tarragon")) as store:
        listed = [candidate for candidate in store.list("candidate") if candidate.get("included", True) and candidate.get("smiles")][:3]
        ran = dict(zip((candidate["id"] for candidate in listed), ("NMRNet", "nmrshiftdb2", "a CSP5 model")))
        kept = {(("test", "methanol"), candidate["smiles"]): Future() for candidate in listed}
        for candidate in listed:
            kept[("test", "methanol"), candidate["smiles"]].set_result(("predicted", entry, ran[candidate["id"]]))
        with consult._kept_lock:
            consult._kept.update(kept)
        try:
            assert consult.persist_cached_predictions(store, list(ran), solvents=["methanol"]) == 3
        finally:
            with consult._kept_lock:
                for key in kept:
                    consult._kept.pop(key, None)
        made = {record["candidate_id"]: record for record in store.list("prediction", status="completed") if record.get("solvent") == "methanol"}
        assert {identifier: made[identifier]["provider"] for identifier in ran} == dict(zip(ran, ("NMRNet", "nmrshiftdb2", "csp5")))
        assert all(made[identifier]["bundle"]["provider"] == made[identifier]["provider"] for identifier in ran)
