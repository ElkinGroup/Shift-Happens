"""Unit tests for physical_extract, persist_cached_predictions atom-ID remapping, and new app helpers."""
from __future__ import annotations

import json
from concurrent.futures import Future
from pathlib import Path

from reactionnmr import consult, consult_tools, multispectral, workspace
from reactionnmr.example import unpack_example
from reactionnmr.store import Store


def test_physical_extract_and_new_app_helpers_in_workspace(tmp_path):
    """workspace.build writes deconvolved_1h.json and pool_leads.json, stays under TARGET_CHARS,
    and app.deconvolved / app.search_pool / app.compile_report work inside run_code."""
    with Store(unpack_example(tmp_path / "tarragon.rnmr", "tarragon")) as store:
        built = workspace.build(store, tmp_path / "folder")
        folder = built["folder"]
        assert (folder / "deconvolved_1h.json").is_file()
        assert (folder / "pool_index.json").is_file()
        assert (folder / "pool_leads.json").is_file()
        deconv = json.loads((folder / "deconvolved_1h.json").read_text(encoding="utf-8"))
        assert deconv["signals"] and deconv["kernel"] is not None
        brief = workspace.brief(built)
        assert len(brief) < workspace.TARGET_CHARS
        assert "deconvolved_1h.json" in brief
        out = consult_tools.run_code(
            folder,
            "import app\n"
            "d = app.deconvolved()\n"
            "print('kernel:', bool(d.get('kernel')))\n"
            "msg = app.compile_report([], unit='', sample='test', path='draft_test.json')\n"
            "print('compiled:', 'Wrote draft_test.json' in msg)\n",
        )
        assert "kernel: True" in out and "compiled: True" in out


def test_persist_cached_predictions_remaps_heavy_and_generated_hydrogen_atom_ids(tmp_path):
    """Persisted CSP5 predictions must remap both heavy-atom and :generated-H- atom_ids so
    multispectral.expected_hc can use them directly during recompare."""
    from rdkit import Chem
    from reactionnmr.adapters.structures import normalize_structure
    from reactionnmr.ui.workbench.session import Session

    store_dir = unpack_example(tmp_path / "tarragon.rnmr", "tarragon")
    smiles = "CCOC(=O)Cc1cc(C)ccc1C"
    sess = Session(store_dir)
    try:
        ids = sess.add_structures([{"text": smiles, "name": "ethyl 2,5-dimethylphenylacetate", "origin": consult.ORIGIN, "note": "test"}])
        cand_id = ids[0]
    finally:
        sess.close()
    with Store(store_dir) as store:
        cand = store.get("candidate", cand_id)
        cand_mol = store.get("molecule", cand["molecule_id"])
        target_exp, lookup = multispectral._expanded(cand_mol)
        assert target_exp is not None and lookup

        # Build a fake CSP5 predict_many entry with DIFFERENT atom_ids (simulating CSP5's independent numbering)
        rec = normalize_structure(smiles, "smiles")
        exp = Chem.AddHs(Chem.MolFromMolBlock(rec.molblock, removeHs=False))
        fake_ids = [f"csp5-atom-{i}" for i in range(exp.GetNumAtoms())]
        h_rows = [{"shift_ppm": 2.30, "atom_ids": [fake_ids[i]]} for i in range(exp.GetNumAtoms()) if exp.GetAtomWithIdx(i).GetAtomicNum() == 1]
        c_rows = [{"shift_ppm": 130.0, "atom_ids": [fake_ids[i]]} for i in range(exp.GetNumAtoms()) if exp.GetAtomWithIdx(i).GetAtomicNum() == 6]
        fake_entry = {
            "molecule": {"id": smiles, "molblock": Chem.MolToMolBlock(exp), "atom_ids": fake_ids},
            "source": {"id": "csp5-many:" + smiles, "molecule_id": smiles,
                       "bundle": {"resonances": {"1H": h_rows, "13C": c_rows}}},
        }
        fut = Future()
        fut.set_result(("predicted", fake_entry, "CSP5"))
        with consult._kept_lock:
            consult._kept[(("test-root", "methanol"), smiles)] = fut
        try:
            written = consult.persist_cached_predictions(store, [cand["id"]], solvents=["methanol"])
            assert written == 1
            pred = [p for p in store.list("prediction", status="completed") if p["candidate_id"] == cand["id"]][-1]
            expected, err = multispectral.expected_hc(cand_mol, pred, "HSQC")
            assert expected and not err
        finally:
            with consult._kept_lock:
                consult._kept.pop((("test-root", "methanol"), smiles), None)


def test_quantum_ab_quartet_karplus_noe_calibration_and_2d_scoring(tmp_path):
    """Layers 1-3: quantum AB roofing, 3D Karplus/NOE, in-tube shift calibration, 2D scoring, and zoom_grid."""
    from reactionnmr import spin_physics

    # 1. Exact quantum AB quartet (dv = 20 Hz, J = 12 Hz -> 4 lines, inner stronger than outer!)
    sim = spin_physics.simulate_spin_system([3.50, 3.55], [(0, 1, 12.0)], mhz=400.0)
    assert sim["n_spins"] == 2 and len(sim["transitions"]) == 4
    intens = [t["intensity"] for t in sim["transitions"]]
    assert intens[1] > intens[0] and intens[2] > intens[3]

    # 2. 3D Karplus 3J_HH and NOE contacts on cyclohexane-type / ethoxy molecule
    kn = spin_physics.conformer_j_noe("CC1CCCC(C)C1", max_confs=4)
    assert kn["conformers"] >= 1 and kn["vicinal_3j_hz"] and kn["noe_contacts"]

    # 3. In-tube Morgan environment delta calibration
    cal = spin_physics.calibrate_tube_shifts([{"smiles": "COc1ccc(C=O)cc1", "deltas": {0: 0.08, 2: -0.05}}], ["COc1ccc(C)cc1"])
    assert cal and cal[0]["n_calibrated"] >= 1

    # 4. zoom_grid.png + 2D connectivity scoring + new app.* helpers in run_code
    with Store(unpack_example(tmp_path / "tarragon.rnmr", "tarragon")) as store:
        built = workspace.build(store, tmp_path / "folder")
        assert built["zoom_grid"] is not None and Path(built["zoom_grid"]).is_file()
        assert len(workspace.brief(built)) < workspace.TARGET_CHARS
        scored = spin_physics.score_2d_connectivity(["C=CCc1ccc(OC)cc1", "CCCCCC"], built["folder"])
        assert scored and scored[0]["ch_matched"] >= 1
        out = consult_tools.run_code(
            built["folder"],
            "import app\n"
            "s = app.simulate_spin_system([3.5, 3.55], [(0, 1, 12.0)])\n"
            "print('ab_lines:', len(s['transitions']))\n"
            "sc = app.score_2d(['C=CCc1ccc(OC)cc1'])\n"
            "print('2d_ok:', len(sc) == 1)\n",
        )
        assert "ab_lines: 4" in out and "2d_ok: True" in out


def test_score_2d_reads_cosy_partners_written_as_row_ids(tmp_path):
    """A COSY partner is a row's id ("H2") or a signal with no carbon ("M5 3.42 (no carbon)"), as the C-H table writes
    them: score_2d read them as numbers and raised on any table with a COSY map."""
    from reactionnmr import connectivity, spin_physics
    rows = [{"id": "H1", "h": 3.60, "c": 62.0, "sign": -1, "kind": "CH2", "cosy": ["H2", "M5 3.42 (no carbon)"], "hmbc": []},
            {"id": "H2", "h": 1.20, "c": 18.0, "sign": 1, "kind": "CH or CH3", "cosy": ["H1"], "hmbc": []}]
    assert [connectivity.partner_shift(partner, rows) for partner in ("H2", "M5 3.42 (no carbon)", "H9", "")] == [1.20, 3.42, None, None]
    (tmp_path / "ch_table.json").write_text(json.dumps({"rows": rows}), encoding="utf-8")
    scored, = spin_physics.score_2d_connectivity(["CCO"], tmp_path)
    assert scored["ch_matched"] == 2 and scored["cosy_hits"] == 1
