"""A 31P{1H} spectrum made from known lines goes the 19F route: read, picked, typed, judged, told to Claude and reported."""
import os
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest
from rdkit import Chem

from reactionnmr import fluorine, phosphorus_types

FREQUENCY = 161.98
POINTS = 65536
TOP, WIDTH = 160., 360.   # ppm: phosphites (+140) down past PF6- (-144)
OXIDE, PHOSPHINE, PHOSPHITE, SALT = ("O=P(c1ccccc1)(c1ccccc1)c1ccccc1", "c1ccc(P(c2ccccc2)c2ccccc2)cc1", "CCOP(OCC)OCC",
                                    "F[P-](F)(F)(F)(F)F.[K+]")
J_PC, J_PF = 104., 710.   # 1J(PC) of a triarylphosphine oxide; 1J(PF) of PF6-
SEPTET = [(-144. + (place - 3) * J_PF / FREQUENCY, 300. * weight, 4.) for place, weight in enumerate((1, 6, 15, 20, 15, 6, 1))]
# Ph3PO with its ipso-13C satellites (three carbons: 1.65 % of the line each, 0.02 ppm isotope shift), PPh3, and PF6-
MIXTURE = [(29.1, 20000., 4.), *[(29.1 - .02 + side * J_PC / 2 / FREQUENCY, 20000. * .0165, 4.) for side in (1, -1)],
           (-5.4, 6000., 4.), *SEPTET]
ACQUISITION = {"relaxation_delay_s": 5., "acquisition_time_s": 1.1, "pulse_program": "zgpg30", "pulse_p0_us": 4., "pulse_p1_us": 12.,
               "carrier_ppm": 0., "proton_decoupled": True}


def spectrum(lines, zero=120., first=500., noise=1., seed=0):
    """Lines (ppm, height in noise widths, full width in Hz) transformed from a decaying signal, with a phase error in degrees
    (as ``test_fluorine.spectrum``, on a 31P axis)."""
    width_hz = WIDTH * FREQUENCY
    time = np.arange(POINTS) / width_hz
    x = TOP - np.arange(POINTS) * WIDTH / POINTS
    fid = np.zeros(POINTS, dtype=complex)
    for ppm, height, width in lines:
        fid += height * noise * np.pi * width / width_hz * np.exp(2j * np.pi * (x[0] - ppm) * FREQUENCY * time - np.pi * width * time)
    fid[0] *= .5
    rng = np.random.default_rng(seed)
    values = np.fft.fft(fid) + rng.normal(0, noise, POINTS) + 1j * rng.normal(0, noise, POINTS)
    values = np.conj(values) * np.exp(1j * np.radians(zero + first * (np.arange(POINTS) / POINTS - .5)))
    return x, values.real, values.imag


def test_signals_are_picked_with_their_satellites_and_the_pf6_septet_is_one_signal():
    result = fluorine.signals(*spectrum(MIXTURE), FREQUENCY, "31P")
    rows = [(signal["id"], round(signal["ppm"], 1), signal["pattern"], signal["satellite_of"]) for signal in result["signals"]]
    assert rows == [("P1", 29.4, "s", "P2"), ("P2", 29.1, "s", None), ("P3", 28.8, "s", "P2"), ("P4", -5.4, "s", None),
                    ("P5", -144.0, "sept", None)]
    septet = result["signals"][4]
    assert septet["couplings_hz"] == [pytest.approx(J_PF, abs=1.)]
    whole = 20000. * 1.033 + 6000. + 300. * 64
    for signal, area in zip([result["signals"][index] for index in (1, 3, 4)], (20000. * 1.033, 6000., 300. * 64)):
        assert signal["share"] == pytest.approx(area / whole, rel=.03)   # a satellite is counted into its parent


def test_noise_alone_gives_no_31p_signal():
    assert fluorine.signals(*spectrum([]), FREQUENCY, "31P")["signals"] == []


@pytest.mark.parametrize("smiles, kind", [
    ("c1ccc(P(c2ccccc2)c2ccccc2)cc1", "triarylphosphine"), ("CCCCP(CCCC)CCCC", "tertiary phosphine"),
    ("O=P(c1ccccc1)(c1ccccc1)c1ccccc1", "phosphine oxide"), ("C[P+](c1ccccc1)(c1ccccc1)c1ccccc1", "phosphonium salt"),
    ("C=P(c1ccccc1)(c1ccccc1)c1ccccc1", "phosphorus ylide"), ("[CH2-][P+](c1ccccc1)(c1ccccc1)c1ccccc1", "phosphorus ylide"),
    ("CCOP(OCC)OCC", "phosphite"), ("CCOP(=O)(OCC)OCC", "phosphate"), ("CCOC(=O)CP(=O)(OCC)OCC", "phosphonate"),
    ("CCOP(=O)OCC", "H-phosphonate"), ("CN(C)P(=O)(N(C)C)N(C)C", "phosphoramide"), ("F[P-](F)(F)(F)(F)F", "hexafluorophosphate"),
    ("ClP(c1ccccc1)c1ccccc1", "other phosphorus"),
])
def test_a_phosphorus_is_named_by_its_type(smiles, kind):
    mol = Chem.MolFromSmiles(smiles)
    index = next(atom.GetIdx() for atom in mol.GetAtoms() if atom.GetAtomicNum() == 15)
    assert phosphorus_types.phosphorus_type(mol, index)[2] == kind


def test_each_type_has_a_range_and_a_bidentate_phosphine_is_one_environment_of_two():
    assert all(entry["low"] < entry["high"] for entry in phosphorus_types.RANGES["types"].values())
    (environment,) = phosphorus_types.expected(Chem.MolFromSmiles("c1ccc(P(CCP(c2ccccc2)c2ccccc2)c2ccccc2)cc1"))
    assert environment["fluorines"] == 2 and environment["type"] == "tertiary phosphine"
    assert environment["predicted"] is None and environment["range"]["low"] <= -13. <= environment["range"]["high"]   # dppe: -13 ppm
    assert "phosphine oxide" in phosphorus_types.kinds_at(29.1) and "PF6-" in phosphorus_types.kinds_at(-144.)


def test_integral_cautions_say_whether_the_decoupling_enhanced_the_signals():
    shifts = [29.1, -5.4, -144.]
    power_gated = fluorine.integral_cautions(ACQUISITION, FREQUENCY, shifts, "31P")
    assert power_gated["flip_degrees"] == 30. and any("Overhauser" in line and "not comparable" in line for line in power_gated["text"])
    assert "phosphorus" in power_gated["text"][0] and "T1 = 10 s" in power_gated["text"][0]
    inverse_gated = fluorine.integral_cautions(dict(ACQUISITION, pulse_program="zgig30"), FREQUENCY, shifts, "31P")
    assert inverse_gated["flip_degrees"] == 30. and any("no nuclear Overhauser effect" in line for line in inverse_gated["text"])


def analysis(tmp_path):
    """Ph3PO, PPh3 and a phosphite listed; a 31P{1H} spectrum of Ph3PO, PPh3 and an unlisted PF6- salt, and a 1H spectrum."""
    from reactionnmr.analysis import AnalysisController
    from reactionnmr.store import Store

    store = Store(tmp_path / "phosphorus.rnmr")
    controller = AnalysisController(store)
    ids = {smiles: controller.add_structure(smiles, smiles)["id"] for smiles in (OXIDE, PHOSPHINE, PHOSPHITE)}
    store.put("reaction", {"reactants": [PHOSPHINE], "reagents": [], "products": [OXIDE], "solvent": "DCM"})
    x, real, imaginary = spectrum(MIXTURE)
    phosphorus = controller.add_experiment({"kind": "31P", "name": "31P", "solvent": "CDCl3", "data": real, "imaginary": imaginary,
                                            "acquisition": ACQUISITION, "axes": [{"isotope": "31P", "values": x, "frequency_mhz": FREQUENCY,
                                                                                  "reference_convention": "H3PO4"}]})
    h = np.linspace(12, -1, 32768)
    controller.add_experiment({"kind": "1H", "name": "1H", "solvent": "CDCl3", "data": 100. / (1 + ((h - 7.5) / .002) ** 2),
                               "axes": [{"isotope": "1H", "values": h, "frequency_mhz": 400., "reference_convention": "TMS"}]})
    return store, ids, phosphorus


def test_the_31p_spectrum_is_evidence_for_each_compound_and_reaches_the_table_the_packet_and_the_report(tmp_path):
    from reactionnmr import consult, evidence, fluorine_evidence, signal_table
    from reactionnmr.result_text import result
    from reactionnmr.screening_workflow import capture_screen_inputs, compute_screen
    from reactionnmr.ui.workbench.report_document import unexplained

    store, ids, experiment = analysis(tmp_path)
    with store:
        assert experiment["isotopes"] == ["31P"]
        screen = compute_screen(store, capture_screen_inputs(store))
        rows = {row["candidate_id"]: row for row in screen["results"]}
        record = screen["phosphorus"]
        assert record["judged"] == experiment["id"] and record["nucleus"] == "31P"
        # each phosphine and its oxide fit the one signal in its type's range; the phosphite has none in 115 to 145 ppm
        assert rows[ids[OXIDE]]["phosphorus"]["status"] == "fits" and "29.10 ppm" in rows[ids[OXIDE]]["phosphorus"]["text"]
        assert rows[ids[PHOSPHINE]]["phosphorus"]["status"] == "fits"
        gone = rows[ids[PHOSPHITE]]["phosphorus"]
        assert gone["status"] == "ruled_out" and "No ³¹P signal between 145.0 to 115.0 ppm, where a phosphite lies" in gone["text"]
        assert "how often such a rule-out is wrong is not known" in gone["text"]
        # evidence only: the sentence joins the reason, the rule's state is left as it was (nothing predicted here)
        assert all(result(row)[0] == "not_checked" for row in rows.values()) and gone["text"] in result(rows[ids[PHOSPHITE]])[1]
        assert [(match["isotope"], round(match["observed_ppm"], 1)) for match in rows[ids[OXIDE]]["matches"]] == [("31P", 29.1)]
        states = {row["id"]: row["state"] for row in fluorine_evidence.signal_rows(record)}
        assert states == {"P1": "satellite", "P2": "assigned", "P3": "satellite", "P4": "assigned", "P5": "unassigned"}
        assert "1 that no listed compound explains" in fluorine_evidence.headline(record)
        html = fluorine_evidence.report_html(record)
        assert "sept, J = 710" in html and "Share of phosphorus" in html and "No 31P shift is predicted" in html

        # (a compound with no predicted shifts is not eligible for the comparison; here it stands for one that has them)
        says = evidence.build(dict(rows[ids[PHOSPHITE]], eligible=True), {}, None, {experiment["id"]: "31P"})["by"]
        assert [(item["technique"], item["says"]) for item in says] == [("³¹P", "against")]
        assert evidence.build(dict(rows[ids[OXIDE]], eligible=True), {}, None, {experiment["id"]: "31P"})["by"][0]["says"] == "supports"

        built = signal_table.build_table(store, experiment["sample_id"], screen)
        (other,) = [entry for entry in built["other_spectra"] if entry["isotopes"] == ["31P"]]
        assert [(item["id"], round(item["ppm"], 1)) for item in other["items"]] == [
            ("P1", 29.4), ("P2", 29.1), ("P3", 28.8), ("P4", -5.4), ("P5", -144.0)]

        packet = consult.packet(store)
        text = consult.question(packet)
        assert "31P, 162 MHz, CDCl3" in text and "share of the 31P area in %" in text and "-144.00 (sept, J = 710" in text
        assert "29.40" not in text   # the satellites are left out
        items = consult.open_items(packet)
        assert {"kind": "31P", "ppm": pytest.approx(-144., abs=.01), "words": "31P -144.0"} in items
        assert [item["words"] for item in consult._explains(SALT, items, None)] == ["31P -144.0"]   # a PF6- salt would explain the septet

        assert unexplained(store, screen, None, []) == [   # the report's list of what no listed compound explains
            {"where": "³¹P", "text": "-144.0 ppm, 42% of the phosphorus seen: no listed compound (PF6-, phosphine by position)."}]
