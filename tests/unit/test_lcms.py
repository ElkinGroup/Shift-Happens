"""LC-MS processing on made-up runs: arrays with known peaks and ions, and a result set written in the instrument's layout."""
import os
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from types import SimpleNamespace

import numpy as np
import pytest

import made_up_result_set
from reactionnmr import lcms
from reactionnmr.adapters import chemstation, openlab
from reactionnmr.ions import family
from reactionnmr.lcms import chromatogram_peaks, combine, interpret, peak_lines
from reactionnmr.models import BridgeError

CINNAMATE = "COC(=O)/C=C/c1ccccc1"   # C10H10O2: [M+H]+ 163.08, [M+Na]+ 185.06
BENZOIC = "OC(=O)c1ccccc1"           # C7H6O2: [M+H]+ 123.04, [M-H]- 121.03


def gaussian(time, centre, width, area):
    return area / (width * np.sqrt(2 * np.pi)) * np.exp(-((time - centre) / width) ** 2 / 2)


def run(uv=True, scan=True):
    """Two compounds, 3:1 by UV area, eluting at 1.0 and 2.0 min; the MS sees each 0.03 min later, over a constant m/z 300."""
    rng = np.random.default_rng(0)
    detectors = []
    if uv:
        time = np.linspace(0, 3, 1801)
        trace = gaussian(time, 1., .03, 3.) + gaussian(time, 2., .03, 1.) + .2 * time + rng.normal(0, .02, len(time))
        other = gaussian(time, 1., .03, 9.)   # at 220 nm the first compound absorbs more: only 254 nm is used
        detectors.append({"name": "DAD1.UV", "kind": "UV", "time_min": time, "labels": np.array([220., 254.]),
                          "data": np.column_stack([other, trace]), "unit": "mAU", "mode": None})
    time, mz = np.linspace(0.01, 3, 600), np.arange(100., 401.)
    data = rng.poisson(20, (len(time), len(mz))).astype(float)
    data[:, mz == 300] += 500000
    for ion, centre, height in ((163, 1.03, 400000), (164, 1.03, 44000), (185, 1.03, 150000), (221, 2.03, 300000)):
        data[:, mz == ion] += (height * np.exp(-((time - centre) / .03) ** 2 / 2))[:, None]
    detectors.append({"name": "MSD1.MS", "kind": "MS", "time_min": time, "labels": mz if scan else mz[:1],
                      "data": data if scan else data[:, :1], "unit": None, "mode": None if scan else "SIM"})
    return {"source": "crude.D", "detectors": detectors, "metadata": {}}


def ions_of(smiles, heights):
    """{"+": {m/z: height}, "-": {...}} for the named ions of a structure's family."""
    found = {"+": {}, "-": {}}
    for ion in family(smiles):
        if ion["ion"] in heights:
            found[ion["polarity"]][ion["mz"]] = heights[ion["ion"]]
    return found


COMPOUNDS = [
    {"rt": 2.0, "uv": 120., "uv_210": 300., "ions": ions_of(CINNAMATE, {"[M+H]+": 4e5, "[M+Na]+": 1.2e5})},
    {"rt": 2.6, "uv": 40., "uv_210": 90., "ions": ions_of(BENZOIC, {"[M-H]-": 2e5})},      # one ion only, and negative
    {"rt": 3.5, "uv": 0., "uv_210": 0., "ions": {"+": {331.3: 3e5, 353.3: 6e4}}},           # nothing listed: no chromophore
    {"rt": 5.6, "uv": 60., "uv_210": 60., "ions": {"+": {412.2: 2e5}}},                     # after the gradient steps back
]


@pytest.fixture(scope="module")
def result_set(tmp_path_factory):
    return made_up_result_set.write(tmp_path_factory.mktemp("lcms"), "crude-7", COMPOUNDS, gradient_back_min=5.2, jitter=False,
                                    vendor_peaks=[("DAD1E", 2.0, 150., 60., 120.), ("DAD1E", 4.1, 90., 40., 3.)])


def test_peaks_carry_their_share_of_the_uv_area_and_the_ions_eluting_with_them():
    result = interpret(run())
    assert (result["trace"], result["ms_signals"], result["delay_from"]) == ("UV 254 nm", ["MSD1.MS"], "estimated from the run")
    assert result["delay_min"] == pytest.approx(.03, abs=.004)
    first, second = result["peaks"]
    assert (first["retention_time_min"], second["retention_time_min"]) == pytest.approx((1., 2.), abs=.01)
    assert (first["area_fraction"], second["area_fraction"]) == pytest.approx((.75, .25), abs=.02)   # on a sloping baseline
    # every ion carries its trace's S/N, for the parent-ion rule and the consultation's question
    assert all(ion["snr"] is None or ion["snr"] > 0 for peak in result["peaks"] for ion in peak["ions"])
    assert len(first["all_snr"]) == len(first["all_ions"]) and any(ion["snr"] for ion in first["ions"])
    # The 13C peak at 164 and the constant m/z 300 of the mobile phase are not ions of the compound.
    assert [ion["mz"] for ion in first["ions"]] == [163., 185.] and [ion["mz"] for ion in second["ions"]] == [221.]
    assert [round(mz) for mz, _ in first["spectra"]["MSD1.MS"]] == [163, 164, 185]                    # kept for isotope checks
    lines = peak_lines(result, [("Methyl cinnamate", CINNAMATE), ("Benzaldehyde", "O=Cc1ccccc1")], polarity="+")
    assert lines[0] == "1.00 min · 75% of the UV 254 nm peak area · m/z 163, 185 → fits Methyl cinnamate ([M+H]+, [M+Na]+)"
    assert lines[1].endswith("m/z 221")   # no listed compound gives that ion in positive mode
    # With the polarity unknown, 221 fits the cinnamate's negative-mode acetate adduct (162.07 + 59.01) by chance.
    assert "[M+CH3COO]-" in peak_lines(result, [("Methyl cinnamate", CINNAMATE)])[1]


def test_without_a_uv_trace_the_ion_groups_are_the_peaks_and_one_selected_ion_is_not_a_spectrum():
    result = interpret(run(uv=False))
    assert result["trace"] == "ion peaks" and result["delay_min"] == 0.
    assert [round(peak["retention_time_min"], 1) for peak in result["peaks"]] == [1., 2.]
    assert [ion["mz"] for ion in result["peaks"][0]["ions"]] == [163., 185.] and result["peaks"][0]["area_fraction"] is None
    only_selected = interpret(run(scan=False))
    assert only_selected["selected_ion_signals"] == ["MSD1.MS"] and all(not peak["ions"] for peak in only_selected["peaks"])
    with pytest.raises(ValueError, match="no UV trace"):
        interpret(run(uv=False, scan=False))
    with pytest.raises(ValueError, match="matching 1D"):
        chromatogram_peaks([0, 1], [0, 1, 2])


def test_a_ripple_as_wide_as_a_peak_and_a_rising_baseline_are_not_peaks():
    time = np.arange(4800) / 600.
    wavy = 30 * np.clip(time - 1, 0, None) + 1.2 * np.sin(2 * np.pi * time / .043) + np.random.default_rng(1).normal(0, .05, len(time))
    assert chromatogram_peaks(time, wavy)["peaks"] == []                                   # some 180 crests, none a peak
    found = chromatogram_peaks(time, wavy + 30 * np.exp(-((time - 3.) / .014) ** 2 / 2))
    assert [round(peak["retention_time_min"], 2) for peak in found["peaks"]] == [3.]
    assert found["ripple"] == pytest.approx(2., rel=.25) and found["peaks"][0]["height"] == pytest.approx(30, abs=2.5)   # 2.4 peak to peak
    assert chromatogram_peaks(time, wavy + 15 * np.exp(-((time - 3.) / .014) ** 2 / 2))["peaks"] == []   # 7.5x the ripple: under UV_SNR
    step = wavy + 40 / (1 + np.exp(-(time - 6.5) / .05))                                   # a wash step is baseline too
    assert chromatogram_peaks(time, step)["peaks"] == []


def test_a_result_set_gives_rows_in_both_modes_with_the_stated_delay_and_the_wash_set_apart(result_set):
    read = openlab.read_run(result_set)
    result = interpret(read)
    assert (result["trace"], result["area_channel"], result["channels"]) == ("UV 254 nm", "DAD1E", ["DAD1E", "DAD1B"])
    assert (result["delay_min"], result["delay_from"]) == (pytest.approx(.016), "stated by the run's software")
    assert result["zones"] == {"injection_until_min": None, "wash_from_min": pytest.approx(5.2)}
    rows = result["peaks"]
    # A peak the mass spectrometer alone sees is timed from two or three spectra 0.92 s apart: to about a second.
    assert [round(row["retention_time_min"], 2) for row in rows] == pytest.approx([2.0, 2.6, 3.48, 5.6], abs=.025)
    assert [row["zone"] for row in rows] == [None, None, None, "wash"]
    assert [row["uv"] is not None for row in rows] == [True, True, False, True]
    assert sorted(rows[0]["uv"]["channels"]) == ["DAD1B", "DAD1E"]                         # one peak, found on both channels
    assert [(round(ion["mz"], 1), ion["polarity"]) for ion in rows[0]["ions"]] == [(163.1, "+"), (185.1, "+")]
    assert [(round(ion["mz"], 1), ion["polarity"]) for ion in rows[1]["ions"]] == [(121., "-")]
    assert rows[0]["area_fraction"] == pytest.approx(.75, abs=.03) and rows[3]["area_fraction"] is None   # the wash peak is not counted
    assert lcms.vendor_comparison(read, result) == [{"signal": "DAD1E", "vendor_peaks": 2, "own_peaks": 3, "both": 1,
                                                    "vendor_only": [4.1], "own_only": [pytest.approx(2.6, abs=.01), pytest.approx(5.6, abs=.01)]}]


def test_a_mass_is_seen_when_one_ion_trace_has_a_real_peak_and_the_ions_peaking_together_are_counted(result_set):
    rows = interpret(openlab.read_run(result_set))["peaks"]
    listed = [("c", "Methyl cinnamate", CINNAMATE), ("b", "Benzoic acid", BENZOIC), ("t", "TPPO", "O=P(c1ccccc1)(c1ccccc1)c1ccccc1")]
    screen = {"c": {"eligible": True, "pattern": {"matched": 8, "total": 8}}, "b": {"eligible": True, "pattern": {"matched": 8, "total": 8}}}
    result = combine(listed, screen, [], .3, rows, polarity="+")     # the setting says positive; each ion keeps its own mode
    tiers = result["tiers"]
    assert (tiers["c"]["mass"], tiers["c"]["tier"], tiers["c"]["seen"][0]["together"]) == ("seen", "NMR and mass agree", 2)
    assert (tiers["b"]["mass"], tiers["b"]["tier"], tiers["b"]["seen"][0]["together"]) == ("seen", "NMR and mass agree", 1)
    assert tiers["b"]["seen"][0]["matches"][0]["adduct"] == "[M-H]-" and tiers["t"]["mass"] is None
    # What no listed compound takes is the unlisted compound; the wash peak's ion is not handed on, nor matched.
    assert [(round(item["retention_time_min"], 1), [round(mz, 1) for mz in item["mz"]], item["polarity"], item["hand_on"])
            for item in result["unassigned"]] == [(3.5, [331.3, 353.3], ["+", "+"], True)]   # the wash is in no component
    masses, modes = lcms.unexplained_masses(result)
    assert [round(mz, 1) for mz in masses] == [331.3] and modes == {masses[0]: "+"}   # one structure per group and mode, not per adduct
    assert lcms.mass_grade(CINNAMATE, rows) == ("seen", [(163.1, "[M+H]+"), (185.1, "[M+Na]+")])
    assert lcms.mass_grade(BENZOIC, rows) == ("seen", [(121., "[M-H]-")]) and lcms.mass_grade("CCO", rows) == (None, [])
    wash = "CC(C)(C)OC(=O)NCCCCCCCCCCCCCCC(=O)OC"                                   # [M+H]+ 386.3: nothing there
    assert lcms.mass_grade(wash, [dict(rows[3], all_ions=[[386.3, 2e5, "MS +", "+"]])]) == (None, [])   # a peak in the wash never counts
    page = lcms.summary_html(result)
    assert " min: m/z 331.3+ (M ≈ 330.3), m/z 353.3+ (M ≈ 352.3)" in page and "412.2" not in page


def test_typed_masses_count_singly_and_one_mass_at_two_times_is_pointed_out():
    peaks = [{"retention_time_min": 1.0, "area_fraction": .5, "ions": [{"mz": 163.08}, {"mz": 185.06}]},
             {"retention_time_min": 1.4, "area_fraction": .3, "ions": [{"mz": 163.08}, {"mz": 185.06}]},   # the Z isomer elutes later
             {"retention_time_min": 2.0, "area_fraction": .2, "ions": [{"mz": 221.0}]}]
    candidates = [("e", "Methyl (E)-cinnamate", CINNAMATE), ("z", "Methyl (Z)-cinnamate", r"COC(=O)/C=C\c1ccccc1"),
                  ("b", "Benzaldehyde", "O=Cc1ccccc1"), ("t", "TPPO", "O=P(c1ccccc1)(c1ccccc1)c1ccccc1")]
    rows = {"e": {"eligible": True, "pattern": {"matched": 8, "total": 8}},
            "z": {"eligible": True, "pattern": {"matched": 2, "total": 8}},
            "b": {"eligible": True, "mixture_fit": {"call": "present"}}}
    result = combine(candidates, rows, [163.08, 221.0], .3, peaks, polarity="+")
    tiers = {key: value["tier"] for key, value in result["tiers"].items()}
    assert tiers["e"] == "NMR and mass agree" and tiers["z"].startswith("Mass seen, NMR pattern does not fit")
    assert tiers["b"].startswith("NMR fits; mass not seen") and tiers["t"] == "No NMR comparison yet; mass not seen"
    assert [(item["retention_time_min"], item["mz"]) for item in result["unassigned"]] == [(2.0, [221.0])]
    # No ion heights: nothing says which of the two peaks is the E ester, so it is shown at both, marked as a tie.
    assert [(item["chosen"], item["tied"]) for item in result["tiers"]["e"]["seen"]] == [(True, True), (True, True)]
    assert result["unassigned"][0]["neutral_if_protonated"] == pytest.approx([219.993], abs=.001)
    assert result["repeated"][0] == {"mz": 163.1, "polarity": None, "retention_times_min": [1.0, 1.4],
                                     "fits": ["Methyl (E)-cinnamate", "Methyl (Z)-cinnamate"]}
    typed = combine(candidates, rows, [163.08], .3, polarity="+")   # typed in: chosen by the chemist, no retention time
    assert typed["repeated"] == [] and typed["tiers"]["e"]["seen"][0]["retention_time_min"] is None
    assert typed["tiers"]["e"]["mass"] == "seen" and typed["tiers"]["e"]["tier"] == "NMR and mass agree"


def test_a_stretch_gives_its_spectrum_less_the_local_background_and_peaks_of_one_shape_share_a_letter(tmp_path):
    compounds = [{"rt": 1.4, "uv": 30., "uv_max": 248.}, {"rt": 2.0, "uv": 120., "uv_max": 277.}, {"rt": 2.6, "uv": 40., "uv_max": 277.},
                 {"rt": 3.1, "uv": 0., "ions": {"+": {130.2: 5e5}}}, {"rt": 3.5, "uv": 2., "uv_max": 195.}]
    read = openlab.read_run(made_up_result_set.write(tmp_path, "shapes", compounds))
    result = interpret(read)
    kept = lcms.unpack(lcms.pack(read, result))
    array, peaks = kept["array"], result["peaks"]
    assert [round(peak["retention_time_min"], 1) for peak in peaks] == [1.4, 2.0, 2.6, 3.1, 3.5]
    start, end = lcms.peak_stretch(peaks[1])
    assert start == pytest.approx(1.96, abs=.02) and end == pytest.approx(2.04, abs=.02)
    assert lcms.peak_stretch(peaks[3]) == pytest.approx((3.1 - .025, 3.1 + .025), abs=.02)   # no UV peak: about the ions' apex
    spectrum, averaged, background = lcms.stretch_spectrum(array["time_min"], array["data"], start, end)
    recorded = lcms.stretch_spectrum(array["time_min"], array["data"], start, end, background=False)
    assert averaged >= 20 and background >= 16 and recorded[2] == 0
    assert array["labels"][spectrum.argmax()] == pytest.approx(277, abs=1)
    at_190 = array["labels"] == 190.
    assert (recorded[0] - spectrum)[at_190] == pytest.approx(.8, abs=.06)   # the solvent's absorbance at 190 nm, 2.0 min into this gradient
    moment = lcms.stretch_spectrum(array["time_min"], array["data"], 2.0, 2.0)
    assert moment[1:] == (1, 0) and moment[0].max() == pytest.approx(120 * 1.34, rel=.05)   # one moment, as recorded
    time, trace = lcms.wavelength_trace(array, 277.)
    assert time[trace.argmax()] == pytest.approx(2.0, abs=.01)
    # Two peaks absorb with one shape, one with another; ions alone, and a band that only falls from 210 nm, are said so.
    found = lcms.chromophores(peaks, array)
    assert [entry and entry["group"] for entry in found] == [None, "A", "A", None, None]
    assert [entry and entry["maximum_nm"] for entry in found] == [248., 277., 277., None, None]
    assert found[0] is not None and found[3] is None and found[4] == {"maximum_nm": None, "group": None}
    same = lcms.stretch_spectrum(array["time_min"], array["data"][:, array["labels"] >= 210], *lcms.peak_stretch(peaks[2]))[0]
    other = lcms.stretch_spectrum(array["time_min"], array["data"][:, array["labels"] >= 210], *lcms.peak_stretch(peaks[0]))[0]
    mine = spectrum[array["labels"] >= 210]
    assert lcms.match_factor(mine, same) > 999 and lcms.match_factor(mine, other) < 900 and lcms.match_factor(mine, -mine) == 0.
    assert lcms.chromophores(peaks, None) == [None] * 5              # a run saved without its array spectra


def test_a_reagent_that_fits_only_as_an_adduct_is_named_after_every_other_fit():
    dipea, anilide = "CCN(C(C)C)C(C)C", "CCCCCCCCCCCC(=O)Nc1ccccc1"   # [2M+NH4]+ 276.34 and [2M+H]+ 259.31; [M+H]+ 276.23
    def peak(when, *masses):
        return {"retention_time_min": when, "area_fraction": .5, "zone": None, "uv": None, "spectra": {},
                "ions": [{"mz": mz, "height": height, "signal": "MS +", "polarity": "+"} for mz, height in masses],
                "all_ions": [[mz, height, "MS +", "+"] for mz, height in masses]}
    peaks = [peak(1.2, (130.2, 5e5)), peak(3.5, (276.3, 3e5), (259.3, 1e5))]
    combined = combine([("d", "DIPEA", dipea), ("a", "Anilide", anilide)], {}, (), .3, peaks, polarity="+")
    plain = lcms.peak_fits(combined)
    # One peak per compound: DIPEA's own [M+H]+ at 1.2 min holds it, so its dimer ions at 3.5 min are left to the anilide.
    assert [(fit["name"], fit["ions"], fit["together"]) for fit in plain[3.5]] == [("Anilide", ["[M+H]+"], 1)]
    assert [item["chosen"] for item in combined["tiers"]["d"]["seen"]] == [True, False]
    ranked = lcms.peak_fits(combined, reagents={"d"})
    assert [(fit["name"], fit["reagent_adduct"]) for fit in ranked[3.5]] == [("Anilide", False)]
    assert [(fit["name"], fit["ions"], fit["reagent_adduct"]) for fit in ranked[1.2]] == [("DIPEA", ["[M+H]+"], False)]   # its own ion stands
    assert combined["tiers"]["d"]["mass"] == "seen" and len(combined["tiers"]["d"]["seen"]) == 2    # what is seen is unchanged
    assert lcms.own_ion("[M+H]+") and lcms.own_ion("[M-H]-") and lcms.own_ion("M+") and not lcms.own_ion("[M+Na]+")
    lines = peak_lines({"peaks": peaks, "trace": "UV 254 nm"}, [("DIPEA", dipea), ("Anilide", anilide)], polarity="+", reagents=("DIPEA",))
    assert lines[1].endswith("→ fits Anilide ([M+H]+) → only as a reagent's adduct: DIPEA ([2M+H]+, [2M+NH4]+)")
    assert lines[0].endswith("→ fits DIPEA ([M+H]+)")
    unranked = peak_lines({"peaks": peaks, "trace": "UV 254 nm"}, [("DIPEA", dipea), ("Anilide", anilide)], polarity="+")
    assert unranked[1].endswith("→ fits Anilide ([M+H]+); DIPEA ([2M+H]+, [2M+NH4]+)")   # its own ion first, whatever the roles


@pytest.mark.parametrize("row, expected", [
    ({}, None),
    ({"eligible": False, "pattern": {"matched": 8, "total": 8}}, None),
    ({"eligible": True, "pattern": {"matched": 6, "total": 8}, "mixture_fit": {"call": "absent"}}, True),   # the pattern decides
    ({"eligible": True, "pattern": {"matched": 3, "total": 8}, "mixture_fit": {"call": "present"}}, False),
    ({"eligible": True, "pattern": {"matched": 5, "total": 8}}, None),
    ({"eligible": True, "mixture_fit": {"call": "present"}}, True),
    ({"eligible": True, "mixture_fit": {"call": "undetermined"}}, None),
    ({"eligible": True, "screening_score": 95}, None),   # the 1H window score alone never decides
])
def test_the_nmr_verdict_follows_the_pattern_then_the_fit_and_never_the_window_score_alone(row, expected):
    assert lcms.nmr_supports(row) is expected


def fake_rainbow(monkeypatch, datafiles):
    import rainbow
    monkeypatch.setattr(rainbow, "read", lambda path: SimpleNamespace(datafiles=datafiles, metadata={"vendor": "Agilent"}))


def test_a_chemstation_folder_is_read_into_uv_ms_and_other_detector_traces(tmp_path, monkeypatch):
    time = np.linspace(0, 3, 10)
    fake_rainbow(monkeypatch, [
        SimpleNamespace(name="DAD1.UV", detector="UV", xlabels=time, ylabels=np.array([220., 254.]), data=np.ones((10, 2)), metadata={"unit": "mAU"}),
        SimpleNamespace(name="MSD1.MS", detector="MS", xlabels=time, ylabels=np.array([150., 151.]), data=np.ones((10, 2), dtype="uint32"),
                        metadata={"acquisition_mode": "SIM"}),
        SimpleNamespace(name="ADC1A.CH", detector="ELSD", xlabels=time, ylabels=np.array([""]), data=np.ones((10, 1)), metadata={})])
    folder = tmp_path / "crude.D"
    folder.mkdir()
    read = chemstation.read_run(folder)
    assert read["source"] == "crude.D" and [(d["name"], d["kind"], d["unit"], d["mode"]) for d in read["detectors"]] == [
        ("DAD1.UV", "UV", "mAU", None), ("MSD1.MS", "MS", None, "SIM"), ("ADC1A.CH", "other", None, None)]
    assert read["detectors"][2]["labels"].tolist() == [0.]   # a detector without wavelengths or masses
    (folder / "ACQ.M").mkdir()
    (folder / "ACQ.M" / "ACQ.TXT").write_text("Polarity : Negative\n", encoding="utf-8")
    assert [d.get("polarity") for d in lcms.read_run(folder)["detectors"] if d["kind"] == "MS"] == ["-"]   # the run's one stated mode
    with pytest.raises(BridgeError, match="not a ChemStation run folder"):
        chemstation.read_run(tmp_path / "missing.D")
    fake_rainbow(monkeypatch, [])
    with pytest.raises(BridgeError, match="holds no detector signal"):
        chemstation.read_run(folder)

    def broken(path):
        raise Exception("unknown file layout")

    import rainbow
    monkeypatch.setattr(rainbow, "read", broken)
    with pytest.raises(BridgeError, match="could not be read as a ChemStation run folder"):
        chemstation.read_run(folder)


def test_a_dropped_run_folder_is_read_and_its_peaks_and_masses_saved_without_a_dialog(tmp_path, monkeypatch):
    from reactionnmr.analysis import AnalysisController
    from reactionnmr.providers import load_settings
    from reactionnmr.store import Store
    folder = tmp_path / "CRUDE-01.D"
    folder.mkdir()
    monkeypatch.setattr(chemstation, "read_run", lambda path: dict(run(), source=path.name))
    with Store(tmp_path / "project.rnmr") as store:
        controller = AnalysisController(store)
        result = controller.import_path(folder)
        saved = load_settings(store)
        assert result["lcms"] == {"source": "CRUDE-01.D", "peaks": len(saved["lcms_peaks"]), "ions": len(saved["observed_mz"]),
                                  "polarity": None}
        assert "does not record its ion polarity" in result["notes"][0] and "estimated from the run" in result["notes"][1]
        assert saved.get("ms_polarity", "+") == "+"   # nothing in the folder states the mode: the setting is left alone
        (folder / "ACQ.M").mkdir()
        (folder / "ACQ.M" / "ACQ.TXT").write_text("MSD Signal 1\nPolarity Switch Delay    : 25 ms\nPolarity                 : Negative\n",
                                                  encoding="utf-16")
        assert controller.import_path(folder)["lcms"]["polarity"] == "-" and load_settings(store)["ms_polarity"] == "-"
        (folder / "ACQ.M" / "ACQ.TXT").write_text("Polarity : Positive\nMSD Signal 2\nPolarity : Negative\n", encoding="utf-8")
        assert controller.import_path(folder)["lcms"]["polarity"] is None   # a switching run does not decide it
        assert result["lcms"]["peaks"] >= 2 and result["lcms"]["ions"] >= 2 and result["experiment_ids"] == []
        assert saved["lcms_source"] == "CRUDE-01.D" and saved["observed_mz"] == sorted(saved["observed_mz"])
        monkeypatch.setattr(chemstation, "read_run", lambda path: dict(run(scan=False), source=path.name))
        assert "has no full-scan MS signal" in controller.import_path(folder)["notes"][0]


def test_a_lone_secondary_adduct_is_not_a_mass_and_an_unexplained_main_ion_is_said():
    """A [M+K]+ at under 1% of a peak's tallest ion made a small compound's mass seen there and hid that the peak's
    tallest ion was unexplained."""
    from reactionnmr.headless import open_peak_text
    benzaldehyde = "O=Cc1ccccc1"   # [M+H]+ 107.05, [M+K]+ 145.01

    def peak(*masses):
        return {"retention_time_min": 2.0, "area_fraction": .5, "zone": None, "uv": None, "spectra": {},
                "ions": [{"mz": masses[0][0], "height": masses[0][1], "signal": "MS +", "polarity": "+", "snr": masses[0][2]}],
                "all_ions": [[mz, height, "MS +", "+"] for mz, height, _ in masses], "all_snr": [snr for _, _, snr in masses]}
    alone = combine([("b", "Benzaldehyde", benzaldehyde)], {}, (), .3, [peak((330.2, 5e6, 2000.), (145.0, 4e4, 70.))], polarity="+")
    assert alone["tiers"]["b"]["mass"] is None and alone["unassigned"] == []   # a lone ion with no UV: real, not listed, no open peak
    beside = combine([("b", "Benzaldehyde", benzaldehyde)], {}, (), .3,
                     [peak((330.2, 5e6, 2000.), (107.05, 6e4, 40.), (145.0, 4e4, 70.))], polarity="+")
    assert beside["tiers"]["b"]["mass"] == "seen" and beside["tiers"]["b"]["seen"][0]["together"] == 2
    assert beside["unassigned"] == []   # the lone 330.2 ion is real but not listed: other ions of benzaldehyde's component
    assert open_peak_text({"time_min": 2.0, "mz": [330.2], "uv_share": .5, "main_ion": 330.2}) == \
        "main ion not explained: m/z 330.2 at 2.00 min, 50% of the UV area"
    assert lcms.first_ion("[M+Na]+") and lcms.first_ion("M+") and not lcms.first_ion("[M+NH4]+")


def test_a_run_kept_without_s_n_gets_it_from_its_traces_when_the_project_opens(result_set, tmp_path):
    from reactionnmr.analysis import AnalysisController
    from reactionnmr.providers import load_settings
    from reactionnmr.store import Store
    read = openlab.read_run(result_set)
    result = interpret(read)
    traces = lcms.pack(read, result)
    old = [{key: value for key, value in peak.items() if key != "all_snr"} | {"ions": [{key: value for key, value in ion.items() if key != "snr"}
                                                                                  for ion in peak["ions"]]} for peak in result["peaks"]]
    filled = lcms.fill_snr(old, traces)
    pairs = [(a, b) for peak, again in zip(result["peaks"], filled) for a, b in zip(peak.get("all_snr") or [], again.get("all_snr") or [])
             if a is not None]
    assert pairs and all((a >= lcms.SNR_PARENT) == (b >= lcms.SNR_PARENT) for a, b in pairs)   # the rule's side of 25 is kept
    assert lcms.fill_snr(result["peaks"], traces) is result["peaks"]   # a run with S/N is left as it is
    with Store(tmp_path / "old.rnmr") as store:
        store.put("settings", {"id": "project-policy", "lcms_peaks": old, "lcms_traces": store.write_artifact(traces, ".npz")})
        AnalysisController(store)
        assert all("all_snr" in peak for peak in load_settings(store)["lcms_peaks"] if peak.get("all_ions"))


def _made_peak(when, ions, uv=None):
    """A run peak in ``interpret``'s shape: ``ions`` as (m/z, height, S/N); ``uv`` its area share, or None for ions only."""
    top = max((height for _, height, _ in ions), default=1.)
    return {"retention_time_min": when, "ion_time_min": when if ions else None, "zone": None, "area_fraction": uv,
            "uv": {"channels": {"DAD": {"start_min": when - .06, "end_min": when + .06}}, "on": "DAD", "retention_time_min": when} if uv is not None else None,
            "ions": [{"mz": mz, "height": height, "signal": "MS +", "polarity": "+", "snr": snr} for mz, height, snr in ions if snr >= 25],
            "all_ions": [[mz, height, "MS +", "+"] for mz, height, _ in ions], "all_snr": [snr for _, _, snr in ions],
            "spectra": {"MS +": [[mz, height / top] for mz, height, _ in ions]} if ions else {}}


def test_a_run_becomes_one_component_per_compound():
    """Faults seen on real crudes: hundreds of entries where the UV trace had a handful of peaks, an adduct family left as
    five unexplained ions, an iridium pattern read as Br and Cl, a 13C partner asked about as a compound, a fragment as
    another, and background ions in every peak."""
    drift = [_made_peak(1.0 + .9 * k, [(227.1, 2e4, 3.)]) for k in range(6)]   # a drifting ion, S/N 3, all along the run
    peaks = drift + [
        _made_peak(2.0, [], uv=.6),                                                # a UV peak with no ion: does not ionize
        _made_peak(3.0, [(251.2, 9e5, 3000.), (252.2, 1.6e5, 700.), (273.2, 9e4, 290.), (501.4, 5e4, 390.),
                         (523.4, 4e4, 360.), (338.3, 9e4, 240.)], uv=.3),          # [M+H]+, 13C, Na, 2M+H, 2M+Na, M+DMA+H of M 250.2
        _made_peak(4.0, [(769.3, 1.1e6, 9900.), (767.3, 5.3e5, 4800.), (770.3, 3.7e5, 4100.), (768.3, 2.3e5, 2300.)]),   # iridium
        _made_peak(4.5, [(300.2, 6e5, 1100.), (193.1, 1.2e5, 180.)], uv=.1),       # a fragment: loss of 107.1 (C7H9N)
        _made_peak(5.5, [(282.3, 2.5e5, 140.)]),                                    # oleamide, in every run of the batch
    ]
    others = [{"peaks": [_made_peak(5.52, [(282.3, 2e5, 120.)])]} for _ in range(4)]
    found = lcms.components({"peaks": peaks}, others=others, solvents=[("DMA", 87.068414)])
    assert len(found) == 4 and all("minor" not in item for item in found)
    quiet, product, iridium, fragmenting = found
    assert quiet["ionizes"] is False and quiet["uv"]["share"] == .6 and quiet["neutral_mass"] is None
    assert product["neutral_mass"] == pytest.approx(250.19, abs=.05) and len(product["mass_from"]) == 5
    assert {item["ion"] for item in product["mass_from"]} == {"[M+H]+", "[M+Na]+", "[2M+H]+", "[2M+Na]+", "[M+DMA+H]+"}
    assert 252.2 in [ion["mz"] for ion in product["ions"]] and not product["fragments"]   # the 13C partner is folded in
    assert iridium["isotopes"]["pattern"] == "Ir" and iridium["uv"] is None and len(iridium["ions"]) == 4
    assert iridium["mass_from"][0]["mz"] == 769.3   # read from the 193Ir ion, not the lighter 191Ir one that leads the cluster
    assert fragmenting["fragments"] == [{"mz": 193.1, "loss": 107.1, "loss_formula": "C7H9N"}]
    assert not any(round(ion["mz"]) in (227, 282) for item in found for ion in item["ions"])   # background is in no component
    alone = lcms.components({"peaks": peaks}, listed=False)   # without the batch, oleamide is a real component (one ion: not listed), named
    assert [item["contaminant"] for item in alone if item["contaminant"]] == ["oleamide [M+H]+"]
    time, labels = np.linspace(0, 7, 701), np.arange(100., 801.)
    data = np.zeros((len(time), len(labels)))
    data[300:302, labels == 251.] = 1e7    # the product's ion clipped at the detector's ceiling: a flat top of two scans
    data[400, labels == 769.] = 1.1e6
    detector = {"name": "MS +", "kind": "MS", "polarity": "+", "time_min": time, "labels": labels, "data": data}
    clipped = lcms.components({"peaks": peaks, "detectors": [detector]}, others=others, solvents=[("DMA", 87.068414)])
    assert [item["saturated"] for item in clipped] == [False, True, False, False]
    data[301, labels == 251.] = 8e6        # one scan at the run's largest count is its tallest ion, not a clipped one
    assert not any(item["saturated"] for item in lcms.components({"peaks": peaks, "detectors": [detector]}, others=others))
    assert product["mass_note"] is None and lcms.components({"peaks": peaks}, tolerance_da=.01)[1]["mass_note"].startswith("its ions give M from")


def test_a_compound_exists_by_its_own_s_n_and_only_thirty_are_shown():
    """The rule: the one floor of every method is a signal-to-noise ratio: a compound is an entry when its
    top ion stands S/N 25, however small beside the run's tallest; past the 30 shown it stays matchable as other ions."""
    peaks = [_made_peak(3.0, [(251.2, 9e5, 3000.), (273.2, 9e4, 290.)], uv=.9),
             _made_peak(3.1, [(149.0, 4e3, 29.)]),     # 0.4 % of the tallest, S/N 29: an entry of its own
             _made_peak(6.0, [(612.4, 3e3, 30.)]),
             _made_peak(4.0, [(500.3, 2e3, 12.)])]     # S/N 12: no compound
    real = lcms.components({"peaks": peaks}, listed=False)
    assert [item["mass_from"][0]["mz"] for item in real] == [251.2, 149.0, 612.4]   # real: each stands S/N 25
    found = lcms.components({"peaks": peaks})   # listed: a UV peak or two agreeing ions; a lone ion is real, not listed
    assert [item["mass_from"][0]["mz"] for item in found] == [251.2] and found[0]["found"] == {"real": 3, "listed": 1, "shown": 1}
    assert [(ion["mz"], ion.get("other", False)) for ion in found[0]["ions"]][-1] == (149.0, True)   # still matchable there
    many = [_made_peak(1.0 + .2 * k, [(200. + 10 * k, 1e5, 500. - k), (222. + 10 * k, 3e4, 200.)]) for k in range(40)]
    shown = lcms.components({"peaks": many})
    assert len(shown) == lcms.MOST_COMPONENTS and shown[0]["found"] == {"real": 40, "listed": 40, "shown": 30}
    assert any(ion.get("other") for item in shown for ion in item["ions"])   # the ten not shown are other ions of their neighbours


def test_a_boc_compound_without_its_protonated_ion_is_read_from_its_adducts_with_its_losses_named():
    """A real Boc amide gave no [M+H]+; its [M+H-C4H8]+ was read as [M+H]+ of a second compound (M 366 beside M 422)."""
    boc_amide = "CC(C)(C)OC(=O)N1CCC(F)(CNC(=O)c2ccccc2)CC1"   # M 336.18: [M+H]+ 337.19 absent, [M+H-C4H8]+ 281.13, [M+H-Boc]+ 237.14
    ions = [(281.13, 6e5, 6400.), (359.17, 4e5, 4200.), (695.36, 1.8e5, 1900.), (237.14, 3e4, 390.), (335.17, 3.6e5, 4000.)]
    peak = _made_peak(4.4, ions, uv=.6)
    peak["ions"] = [dict(ion, polarity="-" if abs(ion["mz"] - 335.17) < .1 else "+") for ion in peak["ions"]]
    peak["all_ions"] = [[mz, h, "MS -" if abs(mz - 335.17) < .1 else "MS +", "-" if abs(mz - 335.17) < .1 else "+"] for mz, h, _ in ions]
    found = lcms.components({"peaks": [peak]})
    assert len(found) == 1 and found[0]["neutral_mass"] == pytest.approx(336.2, abs=.1)
    assert {item["ion"] for item in found[0]["mass_from"]} == {"[M+Na]+", "[2M+Na]+", "[M-H]-"}
    assert {(round(item["mz"], 1), item["loss_formula"]) for item in found[0]["fragments"]} >= {(281.1, "C4H8"), (237.1, "C5H8O2")}
    seen = combine([("a", "Boc amide", boc_amide)], {}, (), .3, [peak], None)["tiers"]["a"]
    assert seen["mass"] == "seen"


def _mode_peak(when, ions, mode):
    """``_made_peak`` in one mode: ``ions`` as (m/z, height, S/N), none with a UV peak."""
    peak = _made_peak(when, ions)
    signal = f"MS {mode}"
    peak["ions"] = [dict(ion, polarity=mode, signal=signal) for ion in peak["ions"]]
    peak["all_ions"] = [[mz, height, signal, mode] for mz, height, _, _ in peak["all_ions"]]
    peak["spectra"] = {signal: pairs for pairs in peak["spectra"].values()}
    return peak


def test_a_groups_in_source_fragment_makes_the_mass_seen_where_no_parent_ion_does():
    """In electrospray a Boc group falls off, or an alcohol leaves as a cation forms, and a product can appear
    only with the mass of such a fragment. The word for it is "Possibly from fragment": such a fragment of
    a group the structure has, at S/N 25 at one peak, makes its mass seen, as a parent ion would."""
    boc = "CC(C)(C)OC(=O)NCc1ccccc1"   # C12H17NO2, M 207.126: [M+H-C4H8]+ 152.071, [M+H-C5H8O2]+ 108.081

    def place(smiles, ions, mode="+", listed=()):
        entry = combine([("x", "x", smiles), *listed], {}, (), .3, [_mode_peak(2.0, ions, mode)], None)["tiers"]["x"]
        return entry, next((item for item in entry["seen"] if item["mass"]), None)

    entry, seen = place(boc, [(152.07, 3e4, 30.)])   # a Boc compound seen only as [M+H-C4H8]+, S/N 30
    assert entry["mass"] == "seen" and seen["fragment"] == {"adduct": "[M+H-C4H8]+", "mz": 152.07, "snr": 30.}
    assert lcms.strong_case(entry, False) is None   # one ion alone, as a lone [M+H]+ would be
    assert place(boc, [(152.07, 3e4, 10.)])[0]["mass"] is None   # S/N 10: a clue, not the mass
    entry, seen = place(boc, [(152.07, 6e4, 60.), (108.08, 3e4, 30.)])   # with the Boc loss as well: two ions agree
    case = lcms.strong_case(entry, False)
    assert case["fragment"] == "[M+H-C4H8]+" and case["snr"] == 60. and case["fragments"] == ["108.1 ([M+H-C5H8O2]+)"]
    assert lcms.case_clues(case) == "as the fragment [M+H-C4H8]+ (S/N 60), 2 ions agree"
    # an alcohol seen only as its cation, [M+H-H2O]+ (1-phenylethanol, M 122.073: 105.070)
    entry, seen = place("CC(O)c1ccccc1", [(105.07, 5e4, 40.)])
    assert entry["mass"] == "seen" and seen["fragment"]["adduct"] == "[M+H-H2O]+"
    # an acid seen only as [M-H-CO2]- in negative mode (phenylacetic acid, M 136.052: 91.055); the same m/z in positive
    # mode is none of its ions
    entry, seen = place("OC(=O)Cc1ccccc1", [(91.05, 5e4, 40.)], mode="-")
    assert entry["mass"] == "seen" and seen["fragment"]["adduct"] == "[M-H-CO2]-"
    assert place("OC(=O)Cc1ccccc1", [(91.05, 5e4, 40.)], mode="+")[0]["mass"] is None
    # a structure without the group never gets the loss: N-butylbenzamide (M 177.115) has no ion at its M+H-56, 122.06
    assert place("CCCCNC(=O)c1ccccc1", [(122.06, 5e4, 40.)])[0]["mass"] is None
    # a fragment another listed compound gives as its own ion names neither: the Boc amine's [M+H-C5H8O2]+ is
    # benzylamine's [M+H]+, which is seen
    both = combine([("x", "Boc", boc), ("y", "benzylamine", "NCc1ccccc1")], {}, (), .3, [_mode_peak(2.0, [(108.08, 5e4, 40.)], "+")], None)
    assert both["tiers"]["x"]["mass"] is None and both["tiers"]["y"]["mass"] == "seen"


def test_two_compounds_eluting_together_keep_their_own_families_and_a_heavy_ion_is_no_isotopologue():
    # an amide (M 336.2: Na, 2M+Na) and an enaminone (M 299.1, Cl2 pattern 300/302/304), 0.02 min apart
    amide = [(359.17, 4e5, 4200.), (695.36, 1.8e5, 1900.)]
    enaminone = [(300.1, 9e5, 2400.), (302.1, 5.8e5, 1600.), (304.1, 9e4, 640.), (621.2, 6e4, 170.)]
    peaks = [_made_peak(4.40, amide, uv=.5), _made_peak(4.42, enaminone)]
    found = lcms.components({"peaks": peaks})
    assert sorted(item["neutral_mass"] for item in found) == pytest.approx([299.1, 336.2], abs=.1)
    enaminone_row = next(item for item in found if abs(item["neutral_mass"] - 299.1) < .2)
    assert {round(ion["mz"], 1) for ion in enaminone_row["ions"] if ion["role"] == "isotope"} >= {302.1, 304.1}
    # an ion 4 Da heavier and twice as tall is another compound, not an M+4
    lone = lcms._lightest([{"mz": 145.0, "height": 1e4, "polarity": "-", "time": 3.5}, {"mz": 149.0, "height": 2e4, "polarity": "-", "time": 3.5}])
    assert [ion["mz"] for ion in lone[0]] == [149.0, 145.0] and lone[1] == {}


def test_strong_evidence_is_two_agreeing_ions_or_a_parent_with_a_named_fragment_or_pattern():
    assert lcms.strong_evidence(2, None, False, None) and lcms.strong_evidence(1, 30., True, None)
    assert lcms.strong_evidence(1, 30., False, {"pattern": "Cl"}) and not lcms.strong_evidence(1, 30., False, None)
    assert not lcms.strong_evidence(1, 20., True, None)


def test_a_boron_ladder_is_no_iridium_pair_and_is_named_only_when_it_fits():
    """A real cluster at 567 : 568 : 569 = 0.68 : 1 : 0.48 (three boron atoms) had been called Ir; an Ir pair stands two
    units apart at 0.595 : 1 with only a 13C partner between."""
    boron = [[567., .68], [568., 1.], [569., .48]]
    assert lcms._isotopes(boron, 568.) is None and lcms._isotopes(boron, 567.) is None   # not Ir; no ladder without its M-2
    assert lcms._isotopes([[566., .18]] + boron, 568.)["pattern"] == "three B"
    iridium = [[767.3, .595], [768.3, .26], [769.3, 1.], [770.3, .44]]
    assert lcms._isotopes(iridium, 769.3)["pattern"] == "Ir" and lcms._isotopes(iridium, 767.3)["pattern"] == "Ir"
    assert lcms._isotopes([[767.3, .595], [768.3, .9], [769.3, 1.]], 769.3) is None   # a tall middle ion: no Ir
    assert lcms._isotopes([[513.7, .51], [515.7, 1.]], 515.7) is None   # a lone pair 2 Da apart, no 13C partner: no Ir complex


def test_an_isotope_pattern_is_named_only_for_an_element_the_flask_holds():
    """A real pair two units apart at about 1 : 1 had been called bromine in a reaction that held none."""
    flask = {"C", "H", "N", "O", "Cl"}
    pair = [(311.1, 4e5, 400.), (313.1, 3.4e5, 330.), (333.1, 1e5, 100.), (335.1, 8.5e4, 80.)]   # M+2 at 0.85 on [M+H]+ and [M+Na]+
    free, = lcms.components({"peaks": [_made_peak(4.0, pair)]})
    assert free["isotopes"]["pattern"] == "Br"                               # nothing known of the flask: named from the ions alone
    known, = lcms.components({"peaks": [_made_peak(4.0, pair)]}, elements=flask)
    assert known["isotopes"]["pattern"] == lcms.UNEXPLAINED and "313.1 at 0.85" in known["isotopes"]["note"] and "Br" in known["isotopes"]["note"]
    assert lcms.components({"peaks": [_made_peak(4.0, pair)]}, elements=flask | {"Br"})[0]["isotopes"]["pattern"] == "Br"
    dichloro = [[300., 1.], [302., .75], [304., .12]]   # fits Br (M+4 not asked) and two Cl: the flask's own element first
    assert lcms._isotopes(dichloro, 300.)["pattern"] == "Br" and lcms._isotopes(dichloro, 300., flask)["pattern"] == "two Cl"
    # one chlorine needs no source in negative mode ([M+Cl]-); two do, and so does one in positive mode
    assert lcms._in_flask("Cl", {"C", "H"}, "-") and not lcms._in_flask("Cl", {"C", "H"}, "+") and not lcms._in_flask("two Cl", {"C", "H"}, "-")
    assert lcms._in_flask("Br and Cl", {"Br"}, "-") and not lcms._in_flask("three B", {"C"}) and lcms._in_flask("Ir", None)
    # an iridium-like (or boron-like) ladder in a flask without the element is a chance neighbor: not named, no note, no
    # evidence for a compound (real, not listed), and not read from the heavier ion as an iridium complex is
    cluster = [_made_peak(4.0, [(769.3, 1.1e6, 9900.), (767.3, 5.3e5, 4800.), (770.3, 3.7e5, 4100.), (768.3, 2.3e5, 2300.)])]
    assert lcms.components({"peaks": cluster})[0]["isotopes"]["pattern"] == "Ir" and lcms.components({"peaks": cluster}, elements=flask) == []
    real, = lcms.components({"peaks": cluster}, elements=flask, listed=False)
    assert real["isotopes"] is None and real["mass_from"][0]["mz"] == 767.3 and real["listed"] is False


def test_a_loss_is_named_only_when_the_flask_holds_its_elements():
    """Ions eluting with a real diamine had been named Boc and HF losses in a flask taken to hold no fluorine."""
    assert lcms._loss_formula(20.006) == "HF" and lcms._loss_formula(76.07) == "C4H8 + HF"
    flask = {"C", "N", "O"}   # hydrogen is not asked for
    assert lcms._loss_formula(20.006, flask) is None and lcms._loss_formula(76.07, flask) is None
    assert lcms._loss_formula(56.06, flask) == "C4H8" and lcms._loss_formula(74.07, flask) == "C4H8 + H2O"
    assert lcms._loss_formula(17.03, {"C", "O"}) is None and lcms._loss_formula(17.03, flask) == "NH3"
    peak = [_made_peak(4.5, [(300.2, 6e5, 1100.), (280.19, 1.2e5, 180.)], uv=.1)]
    assert lcms.components({"peaks": peak})[0]["fragments"] == [{"mz": 280.19, "loss": 20.01, "loss_formula": "HF"}]
    assert lcms.components({"peaks": peak}, elements=flask)[0]["fragments"] == []   # a clear ion with no named loss is no fragment


def test_a_protecting_groups_loss_is_named_in_its_mode_and_only_where_the_flask_has_the_group():
    """A TBS or TES ether loses its silanol (C6H16OSi, 132.097) from [M+H]+ only; with the flask's structures known
    (``ions.group_losses``) the loss is named only where one of them has the group. Water is named in either mode."""
    from reactionnmr.ions import group_losses
    assert lcms._loss_formula(132.1) == "C6H16OSi" and lcms._loss_formula(132.1, mode="-") is None
    assert lcms._loss_formula(132.1, losses=group_losses(["CCCCO"])) is None
    assert lcms._loss_formula(132.1, losses=group_losses(["CC(C)(C)[Si](C)(C)OCCCC"])) == "C6H16OSi"
    assert lcms._loss_formula(18.01, losses=set()) == "H2O" and lcms._loss_formula(18.01, mode="-") == "H2O"
    assert lcms._loss_formula(43.99, mode="-") == "CO2" and lcms._loss_formula(178.08, mode="-") == "C14H10"
    assert lcms._loss_formula(56.06, losses=group_losses(["CCCCN"])) is None   # no t-butyl group drawn: no isobutene


def _made_traces(ions, when=3.0, level=()):
    """A full-scan MS detector whose traces hold a Gaussian peak at ``when`` for each (m/z, height), and a rising
    level for each m/z in ``level``."""
    time, labels = np.arange(0., 6., .92 / 60), np.round(np.arange(100., 500.05, .1), 1)
    data = np.zeros((len(time), len(labels)))
    for mz, height in ions:
        data[:, np.abs(labels - mz).argmin()] += height * np.exp(-((time - when) / .02) ** 2 / 2)
    for mz in level:
        data[:, np.abs(labels - mz).argmin()] += 2e4 * time
    return {"name": "MS +", "kind": "MS", "polarity": "+", "time_min": time, "labels": labels, "data": data}


def test_a_doubly_charged_ion_is_read_from_the_13c_partner_it_lacks():
    """Two real diamines gave [M+2H]2+ beside [M+H]+, read as [M+H]+ and [2M+H]+ of half the mass: the arithmetic is the
    same. The centroids do not resolve the isotope peak half a unit up; the partner one unit up tells the two apart."""
    ions = [(401.2, 1e6, 3000.), (402.2, 2.6e5, 800.), (201.1, 2e5, 300.)]
    peaks = [_made_peak(3.0, ions)]
    traces = [(mz, height) for mz, height, _ in ions]
    diamine, = lcms.components({"peaks": peaks, "detectors": [_made_traces(traces, level=[202.1])]})   # another compound's rising level is no partner
    assert diamine["neutral_mass"] == pytest.approx(400.2, abs=.05)
    assert {item["ion"]: item["mz"] for item in diamine["mass_from"]} == {"[M+H]+": 401.2, "[M+2H]2+": 201.1}
    # the lower ion with a partner of half the upper's share is a monomer under its dimer; so is any pair without the traces
    monomer = lcms.components({"peaks": peaks, "detectors": [_made_traces(traces + [(202.1, 2.6e4)])]}, listed=False)
    blind = lcms.components({"peaks": peaks}, listed=False)
    assert all(item["ion"] != "[M+2H]2+" for found in (monomer, blind) for part in found for item in part["mass_from"])
    assert 200.1 in [part["neutral_mass"] for part in blind]


def test_an_ion_the_flask_holds_as_drawn_is_read_as_itself():
    """A real photocatalyst cation had been read as [M+H]+ of a compound one unit lighter."""
    cation = [(657.2, 1.1e6, 9900.), (655.2, 6.5e5, 5900.), (658.2, 3.7e5, 4100.), (656.2, 2.3e5, 2300.), (639.19, 8e4, 300.)]
    free, = lcms.components({"peaks": [_made_peak(4.0, cation)]})
    assert free["neutral_mass"] == pytest.approx(656.2, abs=.05) and free["mass_from"][0]["ion"] == "[M+H]+"
    drawn, = lcms.components({"peaks": [_made_peak(4.0, cation)]}, preformed=[(657.1625, "M+")])
    assert drawn["neutral_mass"] == 657.2 and [(item["ion"], item["mz"]) for item in drawn["mass_from"]] == [("M+", 657.2)]
    assert drawn["fragments"] == [{"mz": 639.19, "loss": 18.01, "loss_formula": "H2O"}]   # a loss is measured from the ion itself
    assert drawn["isotopes"]["pattern"] == "Ir"


def test_uv_areas_are_put_on_the_standards_scale():
    def row(rt, area, zone=None):
        return {"retention_time_min": rt, "zone": zone, "uv": {"channels": {"UV 254": {"area": area}}}}

    result = {"area_channel": "UV 254", "peaks": [row(.3, 50., "injection"), row(3.56, 30.), row(4.456, 20.), row(5.0, 60.)]}
    scaled = lcms.per_standard(result, 4.45)
    assert scaled["standard_area"] == 20. and [(item["retention_time_min"], item["per_standard"]) for item in scaled["peaks"]] == [(3.56, 1.5), (5.0, 3.)]
    assert lcms.per_standard(result, 2.0) is None


def test_uv_amounts_are_calibrated_on_a_compound_the_nmr_counted_of_the_same_chromophore():
    """Made-up diode-array run: a standard (band at 265 nm), a calibrant and a target sharing one band at 240 nm (the
    target twice as tall), an aniline whose 254 nm band is lost (210 / 254 nm ratio far above 3), a compound with no
    band above 220 nm, and one with a band at 300 nm that no counted compound has."""
    import numpy as np
    time, wavelengths = np.arange(0., 6., 1 / 300), np.arange(200., 402., 2.)

    def band(centre, width):
        return np.exp(-((wavelengths - centre) / width) ** 2)
    end = np.exp(-(wavelengths - 200.) / 8.)   # absorption rising to the cut-off only
    compounds = {"standard": (4.45, 50., band(265., 12) + .3 * end), "calibrant": (2.0, 10., band(240., 15) + .2 * end),
                 "target": (3.0, 20., band(240., 15) + .2 * end), "aniline": (3.6, 10., band(254., 12) * .05 + end),
                 "alkylbenzene": (5.0, 10., end), "other": (5.5, 10., band(300., 15) + .2 * end)}
    data = np.random.default_rng(0).normal(0., .01, (len(time), len(wavelengths)))
    for rt, height, spectrum in compounds.values():
        data += height * np.exp(-((time - rt) / .02) ** 2)[:, None] * spectrum[None, :]
    peaks = [{"retention_time_min": rt, "zone": None, "uv": {"on": "UV", "channels": {"UV": {"start_min": rt - .08, "end_min": rt + .08, "area": 1.}}}}
             for rt, _, _ in compounds.values()]
    run = {"array": {"labels": wavelengths, "time_min": time, "data": data}, "peaks": peaks}
    given = {"calibrant": {"retention_time_min": 2.0, "per_standard": .01, "name": "the nitrile"},
             "target": {"retention_time_min": 3.0, "per_standard": None},
             "aniline": {"retention_time_min": 3.6, "per_standard": None, "smiles": "CN(C)c1ccccc1"},
             "alkylbenzene": {"retention_time_min": 5.0, "per_standard": None},
             "other": {"retention_time_min": 5.5, "per_standard": None}}
    found = lcms.uv_amounts(run, given)   # no standard: its area would cancel in one run
    assert found["target"]["per_standard"] == pytest.approx(.02, rel=.05) and found["target"]["calibrant"] == "the nitrile"
    assert found["target"]["wavelength"] == pytest.approx(240., abs=2.) and "calibrated on the nitrile" in found["target"]["note"]
    assert found["calibrant"]["per_standard"] is None and "counted by NMR" in found["calibrant"]["note"]
    assert found["aniline"]["per_standard"] is None and "protonated aniline" in found["aniline"]["note"]
    assert found["alkylbenzene"]["per_standard"] is None and "no UV band above 220 nm" in found["alkylbenzene"]["note"]
    assert found["other"]["per_standard"] is None and "no calibrant of this chromophore class" in found["other"]["note"]


def test_the_two_halves_of_one_cleavage_are_fragments_of_their_parent_not_an_open_mass():
    """A dimer's [M+H]+ 241.2 gave 107.1 and 134.1 (241.2 - 107.1): the 134 half, above the parent S/N floor and with a
    weak ion that reads as its [2M+Na]+, was offered as a compound of its own."""
    ions = [(241.15, 6e5, 620.), (134.06, 1e5, 107.), (107.07, 2.3e4, 24.), (289.10, 1e4, 11.)]
    found = lcms.components({"peaks": [_made_peak(4.18, ions, uv=.4)]})
    assert [round(item["neutral_mass"]) for item in found] == [240]
    assert {round(fragment["mz"], 1) for fragment in found[0]["fragments"]} >= {134.1, 107.1}


def test_an_undecided_pair_is_said_both_ways_and_never_a_strong_case():
    """225.2 beside 449.4 whose 13C partner cannot tell M 224 with its dimer from M 448 doubly charged: the ketone of
    M 224 has the same mass as M 448 read doubly charged, the diamine of M 448 as M 224 read singly charged, and the
    listed structures favor the doubly charged reading (two basic nitrogens against none)."""
    other = {"neutral_mass": 448.4, "mass_from": [{"mz": 225.2, "ion": "[M+2H]2+"}, {"mz": 449.4, "ion": "[M+H]+"}]}
    ketone, diamine = "CC(CC(=O)c1ccccc1)c1ccccc1", "CN(CCC(c1ccccc1)CCN(C)c1ccccc1)c1ccccc1"
    listed = [("the ketone", ketone, 224.12), ("the diamine", diamine, 448.29)]
    word, reason = lcms.undecided_word(other, 224.12, listed)
    assert word == "Same mass as M 448.4 read doubly charged"
    assert "[M+H]+ and [2M+H]+ of M 224.2 or as [M+2H]2+ and [M+H]+ of M 448.4" in reason and "favor the doubly charged reading" in reason
    assert lcms.undecided_word(other, 448.29, listed)[0] == "Same mass as M 224.2 read singly charged"
    assert "favor" not in lcms.undecided_word(other, 224.12, [("the ketone", ketone, 224.12), ("an amine", "CNCC", 448.3)])[1]
    component = {"neutral_mass": 224.2, "alternative": other,
                 "mass_from": [{"mz": 225.2, "ion": "[M+H]+"}, {"mz": 449.4, "ion": "[2M+H]+"}]}
    assert lcms.alternative_text(component).startswith("Either M 224.2 ([M+H]+ 225.2, [2M+H]+ 449.4) or M 448.4 ([M+2H]2+ 225.2, [M+H]+ 449.4)")
    place = {"mass": "seen", "chosen": True, "together": 2, "alternative": other, "retention_time_min": 5.75,
             "matches": [{"adduct": "[M+H]+", "mz": 225.2, "snr": 1179., "isotopes": None}, {"adduct": "[2M+H]+", "mz": 449.4, "snr": 167., "isotopes": None}]}
    assert lcms.strong_case({"seen": [place]}, False) is None
    assert lcms.strong_case({"seen": [dict(place, alternative=None)]}, False) is not None
    assert lcms.basic_nitrogens(diamine) == 2 and lcms.basic_nitrogens(ketone) == 0


def test_a_lone_negative_acetate_adduct_does_not_make_the_tallest_ion_an_na_adduct():
    """147.0 (a protonated amine) with a weak negative ion 182.8 that reads as [M+CH3COO]- of M 123.9: the tallest ion
    is [M+H]+ of M 146.0, not [M+Na]+ of M 123.9."""
    peak = _made_peak(3.10, [(146.95, 6e5, 182.), (182.81, 3e4, 29.)], uv=.3)
    peak["ions"] = [dict(ion, polarity="-" if abs(ion["mz"] - 182.81) < .1 else "+") for ion in peak["ions"]]
    peak["all_ions"] = [[mz, h, "MS -" if abs(mz - 182.81) < .1 else "MS +", "-" if abs(mz - 182.81) < .1 else "+"] for mz, h, _ in
                        [(146.95, 6e5, 182.), (182.81, 3e4, 29.)]]
    found = lcms.components({"peaks": [peak]})
    assert [round(item["neutral_mass"]) for item in found] == [146]


def test_an_iridium_complex_is_seen_at_its_own_193ir_cation_with_its_191ir_partner_as_evidence():
    """[Ir(ppy)2(dtbbpy)]+ M+ 769.29 (193Ir), 191Ir at 767.29: the components step tagged 769.2 the M+2 of 767.2. Its own
    cation counts, and the metal pair is its isotope evidence; a lighter ion far off the metal's ratio does not count."""
    from collections import Counter
    match = {"adduct": "M+", "mz": 769.2, "height": 3886., "composition": Counter({"C": 40, "H": 40, "Ir": 1, "N": 4}),
             "role": "isotope", "snr": 41.3, "isotopes": None}
    peak = {"ions": [{"mz": 767.15, "height": 4913.}, {"mz": 769.2, "height": 3886.}]}
    assert lcms._own_isotopologue(match, peak)
    assert not lcms._own_isotopologue(match, {"ions": [{"mz": 767.15, "height": 40.}]})   # 1 % of it: no iridium pair
    assert not lcms._own_isotopologue(dict(match, composition=Counter({"C": 40, "H": 40, "N": 4})), peak)   # no metal
    assert not lcms._own_isotopologue(dict(match, adduct="[M+H]+"), peak)
    place = {"mass": "seen", "chosen": True, "together": 1, "retention_time_min": 4.79, "uv": True,
             "matches": [dict(match, metal_pair=True)]}
    assert lcms.strong_case({"seen": [place]}, False)["isotopes"] is True


def test_an_ion_on_a_trace_with_nothing_under_the_instrument_s_threshold_has_a_signal_to_noise():
    """A thresholded trace is zero away from the peak, so no noise can be measured on it: the S/N is then at least
    the height over the smallest value the instrument kept, not unknown (an unknown S/N is never a major ion)."""
    time = np.linspace(0, 5, 501)
    flat = np.zeros_like(time)
    flat[248:253] = [40., 900., 4000., 900., 40.]
    assert lcms._snr(time, flat, 250, 4000.) == 100.
    assert lcms._snr(time, np.zeros_like(time), 250, 0.) is None            # nothing kept at all
    assert lcms._snr(time[249:252], flat[249:252], 1, 4000.) is None        # no point far enough from the peak
