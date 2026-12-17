"""Universal chromatography/MS readers (mzML chromatogram, mzXML, ANDI-MS GC-MS EI .cdf, ANDI-Chrom .cdf,
JCAMP-DX MS, NIST .msp, Mascot .mgf, Shimadzu ASCII), several runs where one was expected, and MS-only end-to-end
pipeline checks."""
from __future__ import annotations

import base64
import zipfile
import zlib
from pathlib import Path

import numpy as np
import pytest
from scipy.io import netcdf_file

import made_up_result_set
from reactionnmr import analysis_report, closing, headless, ions, lcms, workspace
from reactionnmr.adapters import archives, chromatography, instrument_files
from reactionnmr.analysis import AnalysisController
from reactionnmr.models import BridgeError
from reactionnmr.store import Store


def _write_andi_gcms(path: Path, mode: bytes | None = b"Electron Impact") -> Path:
    """Synthetic 70 eV EI GC-MS ANDI-MS (.cdf) with bromobenzene (M+ 156/158, [M-Br]+ 77),
    biphenyl (M+ 154), and D4 siloxane bleed (m/z 281)."""
    times_sec = np.linspace(60.0, 480.0, 220)   # 1.0 to 8.0 min
    t_min = times_sec / 60.0
    mass_list, int_list, scan_index, point_count = [], [], [], []
    rng = np.random.default_rng(7)
    for t in t_min:
        scan_index.append(len(mass_list))
        p_br = float(np.exp(-((t - 2.5) / 0.05) ** 2 / 2))
        p_bi = float(np.exp(-((t - 5.0) / 0.05) ** 2 / 2))
        p_sil = float(np.exp(-((t - 6.8) / 0.06) ** 2 / 2))
        peaks = {
            77.0: 500000.0 * p_br + float(rng.integers(5, 25)),
            156.0: 320000.0 * p_br + float(rng.integers(5, 25)),
            158.0: 312000.0 * p_br + float(rng.integers(5, 25)),
            154.0: 450000.0 * p_bi + float(rng.integers(5, 25)),
            155.0: 58000.0 * p_bi + float(rng.integers(2, 10)),
            281.05: 200000.0 * p_sil + float(rng.integers(5, 20)),
        }
        for mz, inten in sorted(peaks.items()):
            mass_list.append(mz)
            int_list.append(inten)
        point_count.append(len(peaks))
    with netcdf_file(str(path), "w") as nc:
        if mode is not None:
            nc.test_ionization_mode = mode
        nc.test_ionization_polarity = b"Positive Polarity"
        nc.sample_name = b"gcms-cross-coupling"
        nc.createDimension("scan_number", len(times_sec))
        nc.createDimension("point_number", len(mass_list))
        v_t = nc.createVariable("scan_acquisition_time", "d", ("scan_number",))
        v_t[:] = times_sec
        v_i = nc.createVariable("scan_index", "i", ("scan_number",))
        v_i[:] = np.array(scan_index, dtype=np.int32)
        v_c = nc.createVariable("point_count", "i", ("scan_number",))
        v_c[:] = np.array(point_count, dtype=np.int32)
        v_m = nc.createVariable("mass_values", "f", ("point_number",))
        v_m[:] = np.array(mass_list, dtype=np.float32)
        v_y = nc.createVariable("intensity_values", "f", ("point_number",))
        v_y[:] = np.array(int_list, dtype=np.float32)
    return path


def test_andi_gcms_ei_reads_and_identifies_molecular_ion_halogen_and_bleed(tmp_path):
    cdf = _write_andi_gcms(tmp_path / "run.cdf")
    assert instrument_files.is_lcms_path(cdf)
    loaded = chromatography.read_chromatography(cdf)
    assert loaded["kind"] == "run"
    run = loaded["run"]
    assert run["metadata"]["technique"] == "GC-MS" and run["metadata"]["ionization"] == "EI"
    res = lcms.interpret(run)
    assert len(res["peaks"]) >= 2
    assert any(p.get("tic_share") is not None and p["tic_share"] > 0.1 for p in res["peaks"])

    # EI ions.family includes M+ and [M-Br]+
    ei_br = ions.family("Brc1ccccc1", ionization="EI")
    labels = {entry["ion"] for entry in ei_br}
    assert "M+" in labels and "[M-Br]+" in labels

    # Components under EI identify M+ 156 (not 77 base peak!) and flag D4 siloxane bleed
    comps = lcms.components({"peaks": res["peaks"], "detectors": run["detectors"], "metadata": run["metadata"]},
                            elements={"C", "H", "Br"})
    masses = [c["neutral_mass"] for c in comps if not c.get("contaminant")]
    assert any(abs(m - 156.0) <= 0.5 for m in masses if m is not None)
    assert any(abs(m - 154.0) <= 0.5 for m in masses if m is not None)
    assert any(c.get("contaminant") and "siloxane" in c["contaminant"] for c in comps)


def test_an_andi_file_that_does_not_say_how_its_ions_were_made_is_not_called_electron_ionization(tmp_path):
    silent = chromatography.read_chromatography(_write_andi_gcms(tmp_path / "silent.cdf", mode=None))["run"]["metadata"]
    assert silent["technique"] == "MS" and "ionization" not in silent
    spray = chromatography.read_chromatography(_write_andi_gcms(tmp_path / "spray.cdf", mode=b"Electrospray"))["run"]["metadata"]
    assert (spray["technique"], spray["ionization"]) == ("LC-MS", "ESI")


def test_intensities_written_with_an_exponent_are_read_whole(tmp_path):
    msp = tmp_path / "ei.msp"
    msp.write_text("Name: Bromobenzene\nNum Peaks: 3\n77 9.0e+02\n156 1.25e+06\n158 1.22E6\n", encoding="utf-8")
    jdx = tmp_path / "spec.jdx"
    jdx.write_text("##TITLE=Test\n##DATA TYPE= MASS SPECTRUM\n##PEAK TABLE= (XY..XY)\n77, 9.0e+02\n156, 1.25e+06\n158, 1.22E6\n##END=\n",
                   encoding="utf-8")
    for path in (msp, jdx):
        ions = {ion["mz"]: ion for ion in chromatography.read_chromatography(path)["ions"]}
        assert ions[156.]["intensity"] == 1.25e6 and ions[156.]["relative_intensity"] == 1.
        assert ions[77.]["relative_intensity"] == pytest.approx(900 / 1.25e6)


def test_a_jcamp_table_of_y_rows_takes_its_masses_from_the_first_and_last_x(tmp_path):
    jdx = tmp_path / "rows.jdx"
    jdx.write_text("##TITLE=Test\n##DATA TYPE=MASS SPECTRUM\n##XFACTOR=1\n##YFACTOR=2\n##FIRSTX=100\n##LASTX=107\n##NPOINTS=8\n"
                   "##XYDATA=(X++(Y..Y))\n100 0 0 7 0\n104 0 600 0 0\n##END=\n", encoding="utf-8")
    ions = chromatography.read_chromatography(jdx)["ions"]
    assert [(ion["mz"], ion["intensity"]) for ion in ions] == [(105., 1200.), (102., 14.)]
    jdx.write_text(jdx.read_text(encoding="utf-8").replace("##NPOINTS=8", "##NPOINTS=9"), encoding="utf-8")
    with pytest.raises(BridgeError, match="do not fit its FIRSTX, LASTX and NPOINTS"):
        chromatography.read_chromatography(jdx)
    jdx.write_text("##TITLE=Test\n##DATA TYPE=MASS SPECTRUM\n##FIRSTX=100\n##LASTX=107\n##XYDATA=(X++(Y..Y))\n100@A7J0\n##END=\n",
                   encoding="utf-8")
    with pytest.raises(BridgeError, match="compressed"):
        chromatography.read_chromatography(jdx)


def test_a_jcamp_chromatogram_is_a_run_over_time_not_a_mass_spectrum(tmp_path):
    t = np.linspace(0., 300., 61)
    y = 100. * np.exp(-((t - 195.) / 6.) ** 2 / 2)
    jdx = tmp_path / "trace.jdx"
    jdx.write_text("##TITLE=Test\n##DATA TYPE=CHROMATOGRAM\n##XUNITS=SECONDS\n##YUNITS=mAU\n##XYPOINTS=(XY..XY)\n"
                   + "\n".join(f"{ti:.1f}, {yi:.4f}" for ti, yi in zip(t, y)) + "\n##END=\n", encoding="utf-8")
    assert instrument_files.is_lcms_path(jdx)
    loaded = chromatography.read_chromatography(jdx)
    detector = loaded["run"]["detectors"][0]
    assert loaded["kind"] == "run" and detector["kind"] == "UV"
    assert detector["time_min"][int(np.argmax(detector["data"][:, 0]))] == pytest.approx(3.25)
    jdx.write_text("##TITLE=Test\n##DATA TYPE=CHROMATOGRAM\n##XUNITS=MINUTES\n##XYPOINTS=(XY..XY)\n3.2, 500\n5.1, 900\n##END=\n",
                   encoding="utf-8")
    with pytest.raises(BridgeError, match="too few chromatogram points"):
        chromatography.read_chromatography(jdx)


def test_a_headered_table_is_read_by_its_column_names_or_refused(tmp_path):
    t = np.linspace(0., 5., 100)
    y = 100. * np.exp(-((t - 2.) / .05) ** 2 / 2)
    table = tmp_path / "hplc.csv"
    table.write_text("Scan,Time (min),UV (mAU)\n" + "\n".join(f"{i},{ti:.4f},{yi:.4f}" for i, (ti, yi) in enumerate(zip(t, y))),
                     encoding="utf-8")
    detector = chromatography.read_chromatography(table)["run"]["detectors"][0]
    assert detector["time_min"][-1] == pytest.approx(5.) and detector["data"][:, 0].max() == pytest.approx(100., rel=.1)
    spectrum = tmp_path / "ms.csv"
    spectrum.write_text("Intensity,m/z\n900,77.0\n650,156.0\n", encoding="utf-8")
    assert [ion["mz"] for ion in chromatography.read_chromatography(spectrum)["ions"]] == [77., 156.]
    for header in ("Time (min),TIC,BPC", "Time (min),m/z,Intensity"):
        table.write_text(header + "\n" + "\n".join(f"{ti:.4f},{yi:.4f},{yi:.4f}" for ti, yi in zip(t, y)), encoding="utf-8")
        with pytest.raises(BridgeError, match="one time or m/z column and one signal column"):
            chromatography.read_chromatography(table)


def test_an_ion_one_unit_above_a_taller_one_is_its_carbon_isotope_peak_only_when_small_enough():
    assert ions.carbon_isotope_peak(123.06, 7.7, 122.06, 100.) and not ions.carbon_isotope_peak(123.04, 60., 122.06, 100.)
    assert not ions.carbon_isotope_peak(124.06, 7.7, 122.06, 100.)
    kept = chromatography._summarize_ions(np.array([122.06, 123.04, 300.10, 301.10]), np.array([1000., 600., 800., 150.]))
    assert [ion["mz"] for ion in kept] == [122.06, 300.1, 123.04]     # an acid beside its amide stays; 301.1 is 300.1's 13C peak
    group = {"ions": [{"mz": mz, "height": height, "snr": 50., "signal": "MS +"}
                      for mz, height in ((122.06, 1000.), (123.04, 600.), (300.10, 800.), (301.10, 150.))]}
    assert [ion["mz"] for ion in lcms._major(group)] == [122.06, 300.1, 123.04]


def test_mzxml_msp_mgf_jcamp_and_text_formats_route_and_parse(tmp_path):
    # 1. mzXML (20 scans -> full run)
    scans_xml = []
    for i, t_sec in enumerate(np.linspace(10.0, 200.0, 24), 1):
        p = float(np.exp(-((t_sec / 60.0 - 1.5) / 0.08) ** 2 / 2))
        arr = np.array([163.075, 5e5 * p + 50.0, 185.057, 2e5 * p + 20.0], dtype=">f4")
        b64 = base64.b64encode(zlib.compress(arr.tobytes())).decode()
        scans_xml.append(
            f'<scan num="{i}" msLevel="1" polarity="+" retentionTime="PT{t_sec:.2f}S">'
            f'<peaks precision="32" byteOrder="network" compressionType="zlib">{b64}</peaks></scan>'
        )
    mzxml = tmp_path / "run.mzXML"
    mzxml.write_text('<?xml version="1.0"?><mzXML><msRun>' + "".join(scans_xml) + "</msRun></mzXML>", encoding="utf-8")
    assert instrument_files.is_lcms_path(mzxml)
    assert chromatography.read_chromatography(mzxml)["kind"] == "run"

    # 2. NIST .msp
    msp = tmp_path / "ei.msp"
    msp.write_text("Name: Bromobenzene\nNum Peaks: 3\n77 1000\n156 650\n158 630\n", encoding="utf-8")
    assert instrument_files.is_lcms_path(msp)
    msp_res = chromatography.read_chromatography(msp)
    assert msp_res["kind"] == "ions" and msp_res["metadata"]["ionization"] == "EI"

    # 3. Mascot .mgf
    mgf = tmp_path / "ms.mgf"
    mgf.write_text("BEGIN IONS\nPEPMASS=163.0754 900\n163.0754 900\n185.0573 300\nEND IONS\n", encoding="utf-8")
    assert instrument_files.is_lcms_path(mgf)
    assert chromatography.read_chromatography(mgf)["kind"] == "ions"

    # 4. JCAMP-DX MS vs NMR routing
    jdx_ms = tmp_path / "spec.jdx"
    jdx_ms.write_text("##TITLE=Test\n##DATA TYPE= MASS SPECTRUM\n##PEAK TABLE= (XY..XY)\n77, 999\n156, 620\n##END=\n", encoding="utf-8")
    assert instrument_files.is_lcms_path(jdx_ms)
    assert chromatography.read_chromatography(jdx_ms)["kind"] == "ions"

    jdx_nmr = tmp_path / "nmr.jdx"
    jdx_nmr.write_text("##TITLE=Test\n##DATA TYPE= NMR SPECTRUM\n##END=\n", encoding="utf-8")
    assert not instrument_files.is_lcms_path(jdx_nmr)

    # 5. Headered chromatogram CSV vs bare NMR CSV
    chrom_csv = tmp_path / "hplc.csv"
    t = np.linspace(0.0, 5.0, 100)
    y = 100.0 * np.exp(-((t - 2.0) / 0.05) ** 2 / 2)
    chrom_csv.write_text("Time (min),UV (mAU)\n" + "\n".join(f"{ti:.4f},{yi:.4f}" for ti, yi in zip(t, y)), encoding="utf-8")
    assert instrument_files.is_lcms_path(chrom_csv)
    assert chromatography.read_chromatography(chrom_csv)["kind"] == "run"

    bare_csv = tmp_path / "bare.csv"
    bare_csv.write_text("1.0,10.0\n2.0,20.0\n", encoding="utf-8")
    assert not instrument_files.is_lcms_path(bare_csv)

    # 6. Zip-slip rejection
    bad_zip = tmp_path / "slip.zip"
    with zipfile.ZipFile(bad_zip, "w") as zf:
        zf.writestr("../evil.mzML", "bad")
    with pytest.raises(BridgeError, match="unsafe path"):
        archives.unpack(bad_zip)


def test_runs_are_found_down_a_folder_and_of_several_only_a_sure_one_is_taken_unasked(tmp_path):
    folder = tmp_path / "week 3"
    queue = made_up_result_set.write(folder / "lc", "queue", polarities=(), samples=[
        ("blank", "Blank", "A1"), ("XY-2-17", "Sample", "A2"), ("XY-2-18", "Sample", "A3")])
    (folder / "gc").mkdir()
    cdf = _write_andi_gcms(folder / "gc" / "XY 2 18.cdf")
    (folder / "gc" / "notes.txt").write_text("not a run", encoding="utf-8")
    assert chromatography.runs_in(folder) == [cdf, queue]     # a result set is one find; its injections are its own
    found = [run for part in chromatography.runs_in(folder) for run in chromatography.runs(part)]
    assert [(run["name"], run["type"]) for run in found] == [("XY 2 18", "Sample"), ("blank", "Blank"), ("XY-2-17", "Sample"), ("XY-2-18", "Sample")]
    assert chromatography.run_choice(found, ["xy_2_17", "Wittig"]) == ([2], True)        # the one named like the timepoint
    assert chromatography.run_choice(found, ["XY-2-18"]) == ([0, 3], False)              # two named alike: both ticked, the chemist says
    assert chromatography.run_choice(found, ["Reaction mixture"]) == ([], False)         # nothing tells: asked, none ticked
    assert chromatography.run_choice(found[1:3], ["Reaction mixture"]) == ([1], True)    # one sample beside a blank
    # a name that holds the other is a guess for the chemist to confirm; a short one is no guess
    assert chromatography.similar_sample("XY-2-17", "xy_2_17 crude") and chromatography.similar_sample("XY-2-17-LCMS", "XY-2-17")
    assert not chromatography.similar_sample("XY-2-17", "XY-2-18") and not chromatography.similar_sample("A1", "A12")


def test_ms_only_pipeline_runs_end_to_end_without_nmr(tmp_path):
    cdf = _write_andi_gcms(tmp_path / "gcms.cdf")
    proj = tmp_path / "ms_only.rnmr"
    with Store(proj) as store:
        ctrl = AnalysisController(store)
        ctrl.import_path(cdf)
        ctrl.add_structure("Brc1ccccc1", "Bromobenzene", "smiles")
        ctrl.add_structure("c1ccc(-c2ccccc2)cc1", "Biphenyl", "smiles")
        assert not headless.up_to_date(store)
        ready_called = []
        err = headless.analyse(store, ctrl, ready=lambda: ready_called.append(True))
        assert err is None and ready_called == [True]
        assert headless.up_to_date(store)

        ws = tmp_path / "ws"
        workspace.build(store, ws)
        rep = {
            "sample": "GC-MS only",
            "axis_note": "",
            "unit": "",
            "compounds": [
                {
                    "name": "Bromobenzene",
                    "smiles": "Brc1ccccc1",
                    "role": "starting material",
                    "confidence": "probable",
                    "rests_on": ["mass_major_ion"],
                    "amount": "",
                    "amount_basis": "",
                    "assignments": [{"atoms": "M+, [M-Br]+", "nucleus": "GC-MS", "shift": "2.50 min, m/z 156/158, 77"}],
                },
                {
                    "name": "Biphenyl",
                    "smiles": "c1ccc(-c2ccccc2)cc1",
                    "role": "product",
                    "confidence": "probable",
                    "rests_on": ["mass_major_ion"],
                    "amount": "",
                    "amount_basis": "",
                    "assignments": [{"atoms": "M+", "nucleus": "GC-MS", "shift": "5.00 min, m/z 154"}],
                },
            ],
            "sets": [],
            "unknowns": [],
            "absent": [],
            "owners": {},
            "mass_balance": "Bromobenzene and biphenyl seen by GC-MS.",
            "next_experiments": [],
        }
        # Closing checks must not crash when there is no 1H spectrum!
        digest, open_items = closing.checks(ws, rep, store)
        assert "chromatography / MS-only" in digest
        assert not any(closing.required(it) for it in open_items)

        # rule_word on MS-only: probable without reference_spectrum, certain with reference_spectrum
        tbl = analysis_report._table(store)
        assert tbl.get("no_nmr") is True
        assert analysis_report.rule_word(rep["compounds"][0], rep, tbl) == "probable"
        with_ref = dict(rep["compounds"][0], rests_on=["mass_major_ion", "reference_spectrum"])
        assert analysis_report.rule_word(with_ref, rep, tbl) == "certain"
