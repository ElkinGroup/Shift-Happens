"""Unit tests for quantitative 2D ROESY/NOESY integration, distance calibration, 3D restraint scoring,
rigid-cage stereochemistry resolution, and ROESY metadata/connectivity handling."""
import json

import numpy as np
import pytest
from rdkit import Chem

from reactionnmr import analysis_helper, connectivity, detailed, roesy
from reactionnmr.adapters.instrument_files import _acquisition
from reactionnmr.workers import one_enantiomer


def _make_roesy_workspace(tmp_path, monkeypatch):
    """Build a synthetic 2D ROESY workspace with positive diagonal, negative ROE cross-peaks,
    a positive chemical-exchange peak, and a vertical t1 noise ridge on one intense singlet."""
    rng = np.random.default_rng(42)
    n = 512
    axis = np.linspace(0.0, 6.0, n)   # ascending ppm (step ~0.0117 ppm)
    data = rng.normal(0.0, 1.0, (n, n))

    def add_peak(c2, c1, amp, w=0.018):
        g2 = np.exp(-0.5 * ((axis - c2) / w) ** 2)
        g1 = np.exp(-0.5 * ((axis - c1) / w) ** 2)
        data[:] += amp * np.outer(g1, g2)

    # Positive diagonal peaks
    for ppm in (4.50, 3.80, 3.10, 2.20, 1.50, 1.00):
        add_peak(ppm, ppm, 1200.0, w=0.016)

    # Geminal CH2 reference (3.80 <-> 3.10, d = 1.78 A, V_ref ~ 300)
    v_ref = 300.0
    add_peak(3.80, 3.10, -v_ref)
    add_peak(3.10, 3.80, -v_ref)

    # Known ROE at 2.50 A: V = v_ref * (1.78 / 2.50)^6
    v_250 = v_ref * (1.78 / 2.50) ** 6
    add_peak(4.50, 2.20, -v_250)
    add_peak(2.20, 4.50, -v_250)

    # Known ROE at 3.10 A: V = v_ref * (1.78 / 3.10)^6, with a t1 noise ridge along f2 = 1.00
    v_310 = v_ref * (1.78 / 3.10) ** 6
    add_peak(4.50, 1.00, -v_310)
    add_peak(1.00, 4.50, -v_310)
    # Add heavy t1 noise along f2 = 1.00 column
    col_100 = np.abs(axis - 1.00) <= 0.025
    data[:, col_100] += rng.normal(0.0, 18.0, (n, int(col_100.sum())))

    # Positive chemical exchange cross-peak (4.50 <-> 1.50)
    add_peak(4.50, 1.50, +90.0)
    add_peak(1.50, 4.50, +90.0)

    np.save(tmp_path / "S2.x.npy", axis)
    np.save(tmp_path / "S2.y.npy", axis)
    np.save(tmp_path / "S2.npy", data.astype(np.float32))
    (tmp_path / "spectra.json").write_text(json.dumps({
        "spectra": [{"label": "S2", "kind": "ROESY", "isotopes": ["1H", "1H"], "timepoint": "T1",
                     "role": "reaction", "frequency_mhz": 500.0, "noise": 1.0,
                     "acquisition": {"mixing_time_s": 0.2}, "peaks": []}]
    }), encoding="utf-8")
    (tmp_path / "signals.json").write_text(json.dumps({
        "spectra": [{"label": "S1", "kind": "1H", "timepoint": "T1", "analyzed": True,
                     "items": [
                         {"id": "M1", "ppm": 4.50, "range_ppm": [4.47, 4.53], "snr": 200, "needs_owner": True},
                         {"id": "M2", "ppm": 3.80, "range_ppm": [3.77, 3.83], "snr": 200, "needs_owner": True},
                         {"id": "M3", "ppm": 3.10, "range_ppm": [3.07, 3.13], "snr": 200, "needs_owner": True},
                         {"id": "M4", "ppm": 2.20, "range_ppm": [2.17, 2.23], "snr": 200, "needs_owner": True},
                         {"id": "M5", "ppm": 1.50, "range_ppm": [1.47, 1.53], "snr": 200, "needs_owner": True},
                         {"id": "M6", "ppm": 1.00, "range_ppm": [0.97, 1.03], "snr": 200, "needs_owner": True},
                     ]}]
    }), encoding="utf-8")
    (tmp_path / "ch_table.json").write_text(json.dumps({
        "rows": [
            {"id": "H1", "h": 3.80, "c": 44.8, "sign": "-", "kind": "CH2", "signal": "M2"},
            {"id": "H2", "h": 3.10, "c": 44.8, "sign": "-", "kind": "CH2", "signal": "M3"},
            {"id": "H3", "h": 4.50, "c": 90.1, "sign": "+", "kind": "CH or CH3", "signal": "M1"},
            {"id": "H4", "h": 2.20, "c": 32.6, "sign": "+", "kind": "CH or CH3", "signal": "M4"},
            {"id": "H5", "h": 1.00, "c": 13.3, "sign": "+", "kind": "CH or CH3", "signal": "M6"},
        ]
    }), encoding="utf-8")
    monkeypatch.setattr(analysis_helper, "FOLDER", tmp_path)
    analysis_helper._json.cache_clear()
    analysis_helper._MAPS.clear()
    return tmp_path


def test_integrate_2d_and_roesy_distances_recover_distances_and_separate_exchange(tmp_path, monkeypatch):
    _make_roesy_workspace(tmp_path, monkeypatch)
    # 1. integrate_2d separates ROE from exchange and suppresses t1 ridge via symmetry-mate weighting
    res = analysis_helper.integrate_2d("S2", [(3.80, 3.10), (4.50, 2.20), (4.50, 1.00), (4.50, 1.50)])
    assert [r["kind"] for r in res] == ["ROE", "ROE", "ROE", "exchange"]
    assert res[1]["volume"] / res[0]["volume"] == pytest.approx((1.78 / 2.50) ** 6, rel=0.12)

    # 2. roesy_distances auto-detects geminal CH2 reference (3.80/3.10) and recovers 2.50 A and 3.10 A
    out = analysis_helper.roesy_distances()
    assert out["spectrum"] == "S2" and out["mixing_time_s"] == 0.2
    assert len(out["references"]) == 1 and out["references"][0]["f2"] == 3.8 and out["references"][0]["f1"] == 3.1
    by_pair = {(round(r["f2"], 1), round(r["f1"], 1)): r["r_eff"] for r in out["restraints"]}
    assert by_pair[(3.8, 3.1)] == pytest.approx(1.78, abs=0.05)
    assert by_pair[(4.5, 2.2)] == pytest.approx(2.50, abs=0.12)
    assert by_pair[(4.5, 1.0)] == pytest.approx(3.10, abs=0.25)
    assert any(round(e["f2"], 1) == 4.5 and round(e["f1"], 1) == 1.5 for e in out["exchange"])


def test_score_roesy_distinguishes_diastereomers_and_resolves_diastereotopic_ch2():
    """On 1,3-dimethylcyclopentane (cis vs trans), a strong 2.4 A ROE between the two CH methines (C1, C3)
    selects the cis diastereomer over trans, and resolves the diastereotopic CH2 (C2) protons."""
    cis_smi = "C[C@H]1CC[C@@H](C)C1"     # cis-1,3-dimethylcyclopentane (H1 and H3 on same face, ~2.4 A)
    trans_smi = "C[C@H]1CC[C@H](C)C1"   # trans-1,3-dimethylcyclopentane (H1 and H3 on opposite faces, >3.5 A)
    # Atom indices in both SMILES: 0=Me1, 1=CH(1), 2=CH2(4), 3=CH2(5), 4=CH(3), 5=Me3, 6=CH2(2)
    assignments = {
        2.00: 1,         # H1
        2.10: 4,         # H3
        0.95: [0, 5],    # Me1/Me3
        1.80: 6,         # CH2(2) proton A (diastereotopic pair on C6)
        1.20: 6,         # CH2(2) proton B (diastereotopic pair on C6)
    }
    # Strong ROE between H1 (2.00) and H3 (2.10) at 2.45 A, and between 1.80 and Me (0.95) at 2.3 A,
    # while 1.20 is close to H1 (2.00) at 2.3 A
    restraints = [
        (2.10, 2.00, 2.45),
        (1.80, 0.95, 2.30),
        (2.00, 1.20, 2.30),
        (2.10, 1.20, 2.30),
    ]
    result = roesy.score_roesy({"cis": cis_smi, "trans": trans_smi}, assignments, restraints=restraints, conformers=20)
    assert result["best"] == "cis"
    assert result["rankings"][0]["rmse_violation"] < result["rankings"][1]["rmse_violation"]
    assert len(result["diastereotopic"]) == 1
    assert result["diastereotopic"][0]["group"] == "CH2 C6"


def test_one_enantiomer_resolves_rigid_azaadamantane_cage_with_chiral_peptide():
    """Unmarked bridgeheads of a rigid 2-azaadamantane cage leave only one 3D-buildable geometry."""
    cage_peptide = "CC(=O)N[C@H](C(C)(C)C)C(=O)C12CC3CC(CC(C3)N1OC)C2"
    mol = Chem.MolFromSmiles(cage_peptide)
    resolved = one_enantiomer(mol)
    assert resolved is not None
    assert "[C@" in Chem.MolToSmiles(resolved)


def test_connectivity_does_not_mistake_roesy_or_noesy_for_cosy():
    class Experiments:
        def list(self, kind, **_):
            return [{"id": key, "sample_id": "s"} for key in "rnc"] if kind == "experiment" else []

    packet = {"spectra": [{"experiment_id": "r", "kind": "ROESY", "isotopes": ["1H", "1H"]},
                          {"experiment_id": "n", "kind": "NOESY", "isotopes": ["1H", "1H"]},
                          {"experiment_id": "c", "kind": "COSY", "isotopes": ["1H", "1H"]}]}
    maps = connectivity._maps(packet, "s", Experiments())
    assert maps["COSY"]["experiment_id"] == "c"


def test_mixing_time_extracted_for_bruker_roesy_and_noesy():
    roesy_acq = _acquisition({"PULPROG": "<roesyphpr.2>", "P": [0.0] * 15 + [200000.0]}, "roesyphpr.2")
    assert roesy_acq["mixing_time_s"] == pytest.approx(0.2)
    noesy_acq = _acquisition({"PULPROG": "<noesygpphpp>", "D": [0.0] * 8 + [0.5]}, "noesygpphpp")
    assert noesy_acq["mixing_time_s"] == pytest.approx(0.5)


def test_roesy_method_only_included_when_roesy_is_present():
    assert "app.roesy_distances" not in detailed.method(False)
    assert "app.roesy_distances" not in detailed.method(True)
    assert "app.roesy_distances" in detailed.method(False, False, roesy=True)
    assert "flip_cost_A" in detailed.method(False, False, roesy=True)


def test_score_roesy_uff_fallback_on_charged_oxoammonium():
    """Charged [N+]=O oxoammoniums lack MMFF94s parameters and must refine cleanly via UFF fallback."""
    smi = "O=C(NC)C12CC3CC(CC(C)(C3)[N+]1=O)C2"
    # Assign the N-methyl (atom 2) and bridgehead methyl (atom 11) + amide NH (atom 1)
    from rdkit import Chem
    m = Chem.MolFromSmiles(smi)
    n_idx = next(a.GetIdx() for a in m.GetAtoms() if a.GetSymbol() == "N" and a.GetFormalCharge() == 0)
    c_me = [a.GetIdx() for a in m.GetAtoms() if a.GetSymbol() == "C" and a.GetTotalNumHs() == 3]
    out = roesy.score_roesy(
        {"oxo": smi},
        {7.5: n_idx, 2.7: c_me[0], 1.5: c_me[1]},
        restraints=[(7.5, 2.7, 2.5), (7.5, 1.5, 4.5)],
        conformers=8,
    )
    assert out["best"] == "oxo"
    row = out["rankings"][0]
    assert "error" not in row
    assert "strain_kcal" in row
    assert "unrestrained_rmse" in row


def test_score_roesy_pro_r_pro_s_and_flip_cost():
    """Diastereotopic CH2 on (S)-2-butanol gets IUPAC pro-R/pro-S labels and flip_cost_A."""
    smi = "CC[C@@H](O)C"
    # C0(Me), C1(CH2), C2(CH-OH, S), O3, C4(Me)
    out = roesy.score_roesy(
        {"s_butanol": smi},
        {3.8: 2, 1.15: 4, 1.55: 1, 1.40: 1, 0.90: 0},
        restraints=[(3.8, 1.55, 2.3), (1.15, 1.40, 2.4)],
        conformers=16,
    )
    assert len(out["diastereotopic"]) == 1
    d = out["diastereotopic"][0]
    assert ("pro-R" in d["label_a"] and "pro-S" in d["label_b"]) or ("pro-S" in d["label_a"] and "pro-R" in d["label_b"])
    assert "flip_cost_A" in d and "settled" in d
    assert "settled_diastereotopic" in out["rankings"][0]


def test_roesy_distances_rejects_quadrature_ghost_and_t1_ridge(tmp_path):
    """Off-signal t1-ridge ripples and F1 quadrature reflections of intense singlets are rejected."""
    n = 600
    axis = np.linspace(0.0, 12.0, n)
    z = np.zeros((n, n), dtype=float)
    def add_peak(x0, y0, amp, s=0.03):
        xx, yy = np.meshgrid(axis, axis)
        z[:] += amp * np.exp(-0.5 * (((xx - x0) / s) ** 2 + ((yy - y0) / s) ** 2))
    # Diagonal positive
    for p in (1.1, 3.4, 4.0):
        add_peak(p, p, 500.0)
    # Real geminal ROE (negative) at 4.0 <-> 3.4
    add_peak(4.0, 3.4, -120.0)
    add_peak(3.4, 4.0, -120.0)
    # Quadrature ghost at 10.9 <-> 1.1 (midpoint = 6.0 = spectral center) with weak 1D peak at 10.9
    add_peak(10.9, 1.1, -90.0)
    add_peak(1.1, 10.9, -90.0)
    # Off-signal t1 ripple at 1.1 <-> 0.3 (no 1D signal at 0.3)
    add_peak(1.1, 0.3, -40.0)

    # Matching 1D 1H trace: giant singlet at 1.1 (600x), real peaks at 3.4 & 4.0 (80x), tiny blip at 10.9 (10x), nothing at 0.3
    x1d = np.linspace(0.0, 12.0, 2400)
    y1d = np.zeros_like(x1d)
    y1d += 600.0 * np.exp(-0.5 * ((x1d - 1.1) / 0.015) ** 2)
    y1d += 80.0 * np.exp(-0.5 * ((x1d - 3.4) / 0.015) ** 2)
    y1d += 80.0 * np.exp(-0.5 * ((x1d - 4.0) / 0.015) ** 2)
    y1d += 10.0 * np.exp(-0.5 * ((x1d - 10.9) / 0.015) ** 2)
    rng = np.random.default_rng(7)
    y1d += rng.normal(0.0, 1.0, size=x1d.size)
    z += rng.normal(0.0, 0.5, size=z.shape)

    np.save(tmp_path / "S1.x.npy", x1d)
    np.save(tmp_path / "S1.npy", y1d)
    np.save(tmp_path / "S6.x.npy", axis)
    np.save(tmp_path / "S6.y.npy", axis)
    np.save(tmp_path / "S6.npy", z)
    (tmp_path / "spectra.json").write_text(json.dumps({"spectra": [
        {"label": "S1", "kind": "1H", "isotopes": ["1H"], "role": "reaction", "noise": 1.0, "peaks": []},
        {"label": "S6", "kind": "ROESY", "isotopes": ["1H", "1H"], "role": "reaction", "noise": 0.5,
         "acquisition": {"mixing_time_s": 0.2}, "peaks": [[10.9, 1.1, 180.0], [1.1, 0.3, 80.0], [4.0, 3.4, 240.0]]},
    ]}), encoding="utf-8")
    (tmp_path / "signals.json").write_text(json.dumps({"spectra": [
        {"label": "S1", "kind": "1H", "analyzed": True, "noise": 1.0, "items": [
            {"id": "M1", "ppm": 1.1, "range_ppm": [1.07, 1.13], "snr": 600.0, "needs_owner": True},
            {"id": "M2", "ppm": 3.4, "range_ppm": [3.37, 3.43], "snr": 80.0, "needs_owner": True},
            {"id": "M3", "ppm": 4.0, "range_ppm": [3.97, 4.03], "snr": 80.0, "needs_owner": True},
        ]}
    ]}), encoding="utf-8")
    (tmp_path / "ch_table.json").write_text(json.dumps({"rows": [
        {"h": 4.0, "c": 45.0, "sign": "+"}, {"h": 3.4, "c": 45.0, "sign": "+"},
    ]}), encoding="utf-8")

    prev = analysis_helper.FOLDER
    try:
        analysis_helper.FOLDER = tmp_path
        analysis_helper._json.cache_clear()
        analysis_helper._MAPS.clear()
        rd = roesy.roesy_distances("S6")
        pairs = [(round(r["f2"], 1), round(r["f1"], 1)) for r in rd["restraints"]]
        assert (4.0, 3.4) in pairs
        assert (10.9, 1.1) not in pairs
        assert (1.1, 0.3) not in pairs
    finally:
        analysis_helper.FOLDER = prev
        analysis_helper._json.cache_clear()
        analysis_helper._MAPS.clear()
