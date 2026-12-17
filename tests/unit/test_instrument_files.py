"""Bruker folders and JCAMP-DX files are written here byte by byte from the format rules, then read through nmrglue."""
import os
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")


from pathlib import Path

import numpy as np
import pytest

from made_up_samples import ARCHIVES, pack
from reactionnmr.adapters import archives
from reactionnmr.adapters.instrument_files import (bruker_folders, experiment_kind, read_bruker, read_bruker_fid, read_jcamp,
                                                   read_spectra)
from reactionnmr.analysis import AnalysisController
from reactionnmr.models import BridgeError
from reactionnmr.processed_spectra import ensure_processing
from reactionnmr.processing import rephase
from reactionnmr.store import Store


def parameters(path, **values):
    lines = ["##TITLE= Parameter file", "##JCAMPDX= 5.0", "##DATATYPE= Parameter Values"]
    lines += [f"##${key}= {f'<{value}>' if isinstance(value, str) else value}" for key, value in values.items()]
    path.write_text("\n".join([*lines, "##END=", ""]), encoding="utf-8")


def processing(first_ppm, width_ppm, frequency, points, nucleus, tile=None):
    """TopSpin's description of one processed dimension."""
    return dict(BYTORDP=0, DTYPP=0, NC_proc=-3, OFFSET=first_ppm, SW_p=width_ppm * frequency, SF=frequency, SI=points,
                XDIM=tile or points, AXNUC=nucleus)


def bruker_1d(experiment, nucleus, peaks, *, pulse_program="zg30", solvent="CDCl3", first_ppm=12.0, width_ppm=16.0,
              frequency=400.13, points=4096, processed=True):
    (experiment / "pdata" / "1").mkdir(parents=True)
    parameters(experiment / "acqus", NUC1=nucleus, SOLVENT=solvent, PULPROG=pulse_program, EXP="TEST", BYTORDA=0)
    (experiment / "fid").write_bytes(b"\0" * 64)
    if processed:
        axis = first_ppm - np.arange(points) * width_ppm / points
        signal = sum(np.exp(-((axis - ppm) / (width_ppm / 400)) ** 2) for ppm in peaks)
        parameters(experiment / "pdata" / "1" / "procs", **processing(first_ppm, width_ppm, frequency, points, nucleus))
        (signal * 8000).astype("<i4").tofile(experiment / "pdata" / "1" / "1r")   # stored as integers times 2**-NC_proc


def test_a_processed_spectrum_keeps_topspins_imaginary_part_and_what_its_integrals_depend_on(tmp_path):
    experiment = tmp_path / "sample" / "5"
    bruker_1d(experiment, "19F", [-63.0], pulse_program="zgfhigqn", first_ppm=5., width_ppm=230., frequency=470.6, points=4096)
    without = read_bruker(experiment / "pdata" / "1")
    assert "imaginary" not in without and without["acquisition"]["proton_decoupled"] is None   # no pulse program stored with it
    stored = np.arange(4096)
    stored.astype("<i4").tofile(experiment / "pdata" / "1" / "1i")
    acqus = (experiment / "acqus").read_text(encoding="utf-8").replace("##END=", "\n".join([
        "##$D= (0..3)", "0 2.5 0 0", "##$P= (0..3)", "5 15 0 0", "##$O1= -47060", "##$BF1= 470.6", "##$SW_h= 108238", "##$TD= 131072", "##END="]))
    (experiment / "acqus").write_text(acqus, encoding="utf-8")
    (experiment / "pulseprogram").write_text("; cpd2: decoupling according to sequence defined by cpdprg2\n1 ze\n  d1 do:f2\n"
                                             "  p1 ph1\n  go=2 ph31 cpd2:f2\nexit\n", encoding="utf-8")
    spectrum = read_bruker(experiment / "pdata" / "1")
    assert spectrum["kind"] == "19F" and np.allclose(spectrum["imaginary"], stored / 8)
    record = spectrum["acquisition"]
    assert (record["relaxation_delay_s"], record["pulse_p0_us"], record["pulse_p1_us"]) == (2.5, 5., 15.)
    assert record["carrier_ppm"] == pytest.approx(-100.) and record["acquisition_time_s"] == pytest.approx(131072 / 2 / 108238)
    assert record["proton_decoupled"] is True
    (experiment / "pulseprogram").write_text("; no cpd here, only a comment\n1 ze\n  d1\n  p0 ph1\n  go=2 ph31\nexit\n", encoding="utf-8")
    assert read_bruker(experiment / "pdata" / "1")["acquisition"]["proton_decoupled"] is False


def test_topspins_short_name_for_pyridine_is_read_as_the_solvent_the_predictor_has_a_model_for(tmp_path):
    from reactionnmr.adapters import csp5
    experiment = tmp_path / "sample" / "1"
    bruker_1d(experiment, "1H", [7.2], solvent="Pyr")
    solvent = read_bruker(experiment / "pdata" / "1")["solvent"]
    assert solvent == "pyridine-d5"
    assert csp5.solvent_model(solvent, {"solvent_model_sha256": {"CSP5-1H-pyridine-d5": "0" * 64}}) == "CSP5-1H-pyridine-d5"


def test_a_sample_folder_gives_every_processed_supported_experiment_and_names_the_rest(tmp_path):
    sample = tmp_path / "sample"
    bruker_1d(sample / "1", "1H", [7.26])
    bruker_1d(sample / "2", "1H", [7.26], processed=False)
    bruker_1d(sample / "3", "11B", [30.0], first_ppm=100, width_ppm=200, frequency=128.38)
    bruker_1d(sample / "4", "31P", [29.1], pulse_program="zgpg30", first_ppm=100, width_ppm=300, frequency=161.98)
    bruker_1d(sample / "10", "13C", [77.2], pulse_program="dept135", first_ppm=220, width_ppm=240, frequency=100.61)
    assert [folder.parent.parent.name for folder in bruker_folders(sample)] == ["1", "2", "3", "4", "10"]
    spectra, skipped = read_spectra(sample)
    assert [spectrum["name"] for spectrum in spectra] == ["sample/1 1H", "sample/4 31P", "sample/10 DEPT"]
    assert len(skipped) == 2 and "sample/2 holds only a raw FID" in skipped[0] and "11B" in skipped[1]
    phosphorus = spectra[1]["axes"][0]
    assert (phosphorus["isotope"], phosphorus["reference_compound"]) == ("31P", "H3PO4")   # its file's referencing, to 85 % H3PO4
    assert abs(phosphorus["values"][np.argmax(spectra[1]["data"])] - 29.1) < .1
    assert [spectrum["name"] for spectrum in read_spectra(sample / "1" / "fid")[0]] == ["sample/1 1H"]   # any file inside
    assert [spectrum["name"] for spectrum in read_spectra(tmp_path)[0]] == ["sample/1 1H", "sample/4 31P", "sample/10 DEPT"]   # one level up
    with pytest.raises(BridgeError, match="only a raw FID"):
        read_spectra(sample / "2")
    with pytest.raises(BridgeError, match="was not found"):   # not the experiments beside a path that does not exist
        read_spectra(sample / "11")
    (tmp_path / "empty").mkdir()
    with pytest.raises(BridgeError, match="No spectrum was found in empty. Add a Bruker sample folder"):
        read_spectra(tmp_path / "empty")


def bruker_fid(experiment, peaks_ppm, *, nucleus="1H", pulse_program="zg30", phase_error=50., points=8192, base=400.13,
               width_ppm=16., centre_ppm=6.):
    """A raw FID as the spectrometer writes it: interleaved 32-bit real and imaginary points, no digital-filter delay."""
    experiment.mkdir(parents=True)
    width = width_ppm * base
    parameters(experiment / "acqus", NUC1=nucleus, SOLVENT="CDCl3", PULPROG=pulse_program, EXP="TEST", BYTORDA=0, DTYPA=0,
               TD=2 * points, SW_h=width, BF1=base, SFO1=base + centre_ppm * base * 1e-6, O1=centre_ppm * base,
               DECIM=1, DSPFVS=20, GRPDLY=-1.0, AQ_mod=3)
    time_s = np.arange(points) / width
    signal = sum(np.exp(2j * np.pi * (ppm - centre_ppm) * base * time_s - time_s / .3) for ppm in peaks_ppm)
    signal = 1e6 * signal * np.exp(1j * np.deg2rad(phase_error))
    np.column_stack([signal.real, signal.imag]).astype("<i4").tofile(experiment / "fid")


def test_raw_two_dimensional_data_and_raw_dept_are_left_out_with_the_reason(tmp_path):
    bruker_fid(tmp_path / "sample" / "1", [40.], nucleus="13C", pulse_program="dept135", base=100.61, width_ppm=240., centre_ppm=100.)
    with pytest.raises(BridgeError, match="dept135.*is not transformed here"):
        read_bruker_fid(tmp_path / "sample" / "1")
    (tmp_path / "sample" / "2").mkdir()
    parameters(tmp_path / "sample" / "2" / "acqus", NUC1="1H", PULPROG="hsqcedetgpsisp2.3")
    (tmp_path / "sample" / "2" / "ser").write_bytes(b"\0" * 64)
    with pytest.raises(BridgeError, match="only raw 2D data"):
        read_spectra(tmp_path / "sample" / "2")


def test_a_transformed_spectrum_keeps_its_imaginary_part_and_a_phase_correction_is_applied_reversibly(tmp_path):
    bruker_fid(tmp_path / "sample" / "1", [7.26, 2.10])
    with Store(tmp_path / "project.rnmr") as store:
        controller = AnalysisController(store)
        experiment = controller.import_file(tmp_path / "sample")[0]
        real, imaginary = store.read_array(experiment["data_hash"]), store.read_array(experiment["imaginary_hash"])
        automatic = ensure_processing(store, experiment["id"])
        from reactionnmr.comparison import load_state, save_state
        state = load_state(store, experiment["id"])
        state.setdefault("processing", {}).update(phase_degrees=[90., 0.], baseline=False, alignment=False)
        save_state(store, experiment["id"], state)
        turned = ensure_processing(store, experiment["id"])
        assert turned["id"] != automatic["id"] and store.read_array(experiment["data_hash"]) is not None
        assert np.allclose(store.read_array(turned["data_hash"]), -imaginary)   # a quarter turn puts the imaginary part on show
        assert np.array_equal(store.read_array(experiment["data_hash"]), real)   # the acquired snapshot is untouched
    assert np.allclose(rephase([1., 3., 1.], [0., 0., 0.], 0., 360.), [np.cos(2 * np.pi / 3), 3., np.cos(2 * np.pi / 3)])


def jcamp(path, *, units="HZ", data_type="NMR SPECTRUM", nucleus="^13C", frequency=100.0, points=2001):
    ppm = np.linspace(200, 0, points)
    x = ppm * (frequency if units == "HZ" else 1)
    y = np.rint(1000 * np.exp(-((ppm - 77.2) / .5) ** 2)).astype(int)
    lines = ["##TITLE=test", "##JCAMP-DX=5.01", f"##DATA TYPE={data_type}", f"##.OBSERVE FREQUENCY={frequency}",
             f"##.OBSERVE NUCLEUS={nucleus}", "##.SOLVENT NAME=CDCl3", f"##XUNITS={units}", "##YUNITS=ARBITRARY UNITS",
             "##XFACTOR=1", "##YFACTOR=1", f"##FIRSTX={x[0]}", f"##LASTX={x[-1]}", f"##NPOINTS={points}", "##XYDATA=(X++(Y..Y))"]
    lines += [f"{x[start]:.4f} " + " ".join(map(str, y[start:start + 10])) for start in range(0, points, 10)]
    path.write_text("\n".join([*lines, "##END=", ""]), encoding="utf-8")
    return path


def test_a_jcamp_axis_in_hz_from_the_edge_is_placed_by_its_shift_reference(tmp_path):
    # TopSpin's export: X runs from the spectral width down to 0 Hz, and .SHIFT REFERENCE gives the first point's shift.
    path = jcamp(tmp_path / "topspin.dx")
    text = path.read_text(encoding="utf-8").replace("##XUNITS=HZ", "##.SHIFT REFERENCE= INTERNAL, CDCl3, 1, 180.5\n##XUNITS=HZ")
    path.write_text(text, encoding="utf-8")
    axis = read_jcamp(path)["axes"][0]["values"]
    assert axis[[0, -1]] == pytest.approx([180.5, -19.5])   # 19.5 ppm below where the bare Hz values would put it
    plain = read_jcamp(jcamp(tmp_path / "mnova.jdx"))["axes"][0]["values"]   # no shift reference: Hz from 0 ppm, as Mnova writes
    assert plain[[0, -1]] == pytest.approx([200, 0])


def jcamp_2d(path, *, scheme="STATES", sequence="hsqcad_auto.jxp", rows=64, columns=80):
    """A 2D NTUPLES file laid out as MestReNova writes it: axes in Hz from 0 ppm, one page per F1 point, only the
    observed nucleus's frequency named. One positive cross-peak at 7.13 / 130.4 ppm, one negative at 3.18 / 40.8."""
    f2 = np.linspace(12.5, -2.5, columns) * 400.0
    f1 = np.linspace(170.0, 0.0, rows) * 400.0 * .25145020
    grid2, grid1 = np.meshgrid(f2 / 400.0, f1 / (400.0 * .25145020))
    data = 1000 * (np.exp(-((grid2 - 7.13) / .1) ** 2 - ((grid1 - 130.4) / 3) ** 2)
                   - .6 * np.exp(-((grid2 - 3.18) / .1) ** 2 - ((grid1 - 40.8) / 3) ** 2))
    lines = ["##TITLE=fraction", "##JCAMPDX=6.0", "##DATATYPE=NDNMRSPECTRUM", "##DATACLASS=NTUPLES", "##NUMDIM=2",
             "##.OBSERVEFREQUENCY=400.0", "##.OBSERVENUCLEUS=^Unknown", "##.SOLVENTNAME=METHANOL-D4",
             f"##.PULSESEQUENCE={sequence}", f"##.ACQUISITIONSCHEME={scheme}", "##NTUPLES=NDNMRSPECTRUM",
             "##VARNAME=FREQUENCY1, FREQUENCY2, SPECTRUM", "##SYMBOL=F1, F2, Y", "##.NUCLEUS=Carbon13, Proton",
             "##VARTYPE=INDEPENDENT, INDEPENDENT, DEPENDENT", "##VARFORM=AFFN, AFFN, AFFN",
             f"##VARDIM={rows}, {columns}, {rows * columns}", "##UNITS=HZ, HZ, ARBITRARY UNITS",
             f"##FIRST={f1[0]}, {f2[0]}, 0", f"##LAST={f1[-1]}, {f2[-1]}, 0", "##FACTOR=1, 1, 0.5"]
    for value, row in zip(f1, np.rint(2 * data).astype(int)):
        lines += [f"##PAGE=F1={value}", f"##FIRST={f1[0]}, {f2[0]}, 0", "##DATATABLE=(F2++(Y..Y)), PROFILE"]
        lines += [f"{start} " + " ".join(map(str, row[start:start + 10])) for start in range(0, columns, 10)]
    path.write_text("\n".join([*lines, "##ENDNTUPLES=NDNMRSPECTRUM", "##END=", ""]), encoding="utf-8")
    return path


def test_a_2d_jcamp_ntuples_spectrum_is_read_with_both_axes_in_ppm_and_its_signs(tmp_path):
    spectrum = read_jcamp(jcamp_2d(tmp_path / "fraction_HSQC.jdx"))
    (f2, f1), data = (axis["values"] for axis in spectrum["axes"]), spectrum["data"]
    assert (spectrum["kind"], spectrum["solvent"], spectrum["processing"]["signed"]) == ("HSQC", "METHANOL-D4", True)
    assert [axis["isotope"] for axis in spectrum["axes"]] == ["1H", "13C"] and data.shape == (64, 80)
    assert spectrum["axes"][1]["frequency_mhz"] == pytest.approx(100.58008)   # 13C from 1H by the IUPAC frequency ratios
    assert f2[[0, -1]] == pytest.approx([12.5, -2.5]) and f1[[0, -1]] == pytest.approx([170.0, 0.0])
    top, bottom = np.unravel_index(np.argmax(data), data.shape), np.unravel_index(np.argmin(data), data.shape)
    assert abs(f2[top[1]] - 7.13) < .2 and abs(f1[top[0]] - 130.4) < 3 and data[top] > 500
    assert abs(f2[bottom[1]] - 3.18) < .2 and abs(f1[bottom[0]] - 40.8) < 3 and data[bottom] < -500   # a CH2, negative
    hmbc = read_jcamp(jcamp_2d(tmp_path / "fraction_HMBC.jdx", scheme="NOT PHASESENSITIVE", sequence="hmbc.jxp"))
    assert (hmbc["kind"], hmbc["processing"]["signed"]) == ("HMBC", False)


def test_a_jcamp_fid_or_unsupported_nucleus_is_refused_with_the_reason(tmp_path):
    with pytest.raises(BridgeError, match="holds a raw FID. Export the transformed spectrum"):
        read_jcamp(jcamp(tmp_path / "raw.dx", data_type="NMR FID"))
    with pytest.raises(BridgeError, match="11B spectrum; this app reads 1H, 13C, 19F and 31P"):
        read_jcamp(jcamp(tmp_path / "boron.jdx", nucleus="^11B"))
    phosphorus = read_jcamp(jcamp(tmp_path / "phosphorus.jdx", nucleus="^31P", frequency=161.98))
    assert phosphorus["kind"] == "31P" and phosphorus["axes"][0]["reference_compound"] == "H3PO4"
    (tmp_path / "broken.jdx").write_text("not a spectrum", encoding="utf-8")
    with pytest.raises(BridgeError):
        read_jcamp(tmp_path / "broken.jdx")


@pytest.mark.parametrize("ending", ARCHIVES)
def test_a_sample_folder_in_any_archive_is_read_like_the_folder_and_leaves_nothing_behind(tmp_path, ending, monkeypatch):
    import tempfile
    sample = tmp_path / "sample"
    bruker_1d(sample / "1", "1H", [7.26])
    bruker_1d(sample / "2", "13C", [77.16], first_ppm=220.0, width_ppm=240.0, frequency=100.6)
    jcamp(sample / "exported.jdx")
    archive = pack(tmp_path / f"Tube-4-234{ending}", sample)
    unpacked = tmp_path / "unpacked"
    unpacked.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(unpacked))
    (spectra, skipped), (plain, _) = read_spectra(archive), read_spectra(sample)
    assert [item["name"] for item in spectra] == [item["name"] for item in plain] == ["sample/1 1H", "sample/2 13C", "exported"] and not skipped
    assert all(np.array_equal(packed["data"], loose["data"]) for packed, loose in zip(spectra, plain))
    assert [Path(item["source_path"]) for item in spectra] == [     # read from the archive, as its record says: never from the copy
        archive / "sample" / "1" / "pdata" / "1", archive / "sample" / "2" / "pdata" / "1", archive / "sample" / "exported.jdx"]
    assert not list(unpacked.iterdir())   # the unpacked copy is removed once the spectra are in memory


def test_a_zip_made_inside_the_sample_folder_a_zip_of_zips_and_one_compressed_spectrum_are_read(tmp_path, monkeypatch):
    import gzip
    import tempfile
    import zipfile
    sample = tmp_path / "sample"
    bruker_1d(sample / "1", "1H", [7.26])
    jcamp(sample / "exported.jdx")
    with zipfile.ZipFile(tmp_path / "Tube-4-234.zip", "w") as packed:   # zipped from inside the folder: named by the zip
        for item in sorted(sample.rglob("*")):
            if item.is_file():
                packed.write(item, item.relative_to(sample).as_posix())
        packed.writestr("__MACOSX/._exported.jdx", "a Finder zip's own folder")
    with zipfile.ZipFile(tmp_path / "drive-download.zip", "w") as packed:   # as a cloud drive hands over a folder of zips
        packed.write(tmp_path / "Tube-4-234.zip", "Tube-4-234.zip")
    (tmp_path / "exported.jdx.gz").write_bytes(gzip.compress((sample / "exported.jdx").read_bytes()))
    unpacked = tmp_path / "unpacked"
    unpacked.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(unpacked))
    for name in ("Tube-4-234.zip", "drive-download.zip"):
        spectra, skipped = read_spectra(tmp_path / name)
        assert [item["name"] for item in spectra] == ["Tube-4-234/1 1H", "exported"] and not skipped
    assert Path(spectra[0]["source_path"]) == tmp_path / "drive-download.zip" / "Tube-4-234" / "1" / "pdata" / "1"
    alone = read_spectra(tmp_path / "exported.jdx.gz")[0]
    assert [item["name"] for item in alone] == ["exported"] and Path(alone[0]["source_path"]) == tmp_path / "exported.jdx.gz" / "exported.jdx"
    assert not list(unpacked.iterdir())


def test_an_archive_that_cannot_be_unpacked_safely_or_holds_no_spectrum_says_so_in_one_sentence(tmp_path, monkeypatch):
    import io
    import tarfile
    import tempfile
    import zipfile
    unpacked = tmp_path / "unpacked"
    unpacked.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(unpacked))
    (tmp_path / "broken.zip").write_bytes(b"not a zip file")
    with pytest.raises(BridgeError, match=r"broken.zip could not be unpacked \(File is not a zip file\)\. Unpack it and add the folder\."):
        read_spectra(tmp_path / "broken.zip")
    (tmp_path / "broken.tar.gz").write_bytes(b"not a tarball")
    with pytest.raises(BridgeError, match=r"broken.tar.gz could not be unpacked .* Unpack it and add the folder\."):
        read_spectra(tmp_path / "broken.tar.gz")
    with zipfile.ZipFile(tmp_path / "paper.zip", "w") as packed:
        packed.writestr("manuscript.txt", "no spectra here")
    with pytest.raises(BridgeError, match="No spectrum was found in manuscript.txt. Add a Bruker sample folder or its .zip, an Mnova document"):
        read_spectra(tmp_path / "paper.zip")
    locked = bytearray((tmp_path / "paper.zip").read_bytes())
    locked[locked.index(b"PK\x01\x02") + 8] |= 1     # the flag a password-protected member carries
    (tmp_path / "locked.zip").write_bytes(bytes(locked))
    with pytest.raises(BridgeError, match="locked.zip is protected by a password. Unpack it with its password and add the folder."):
        archives.unpack(tmp_path / "locked.zip")
    with tarfile.open(tmp_path / "climbing.tar", "w") as packed:
        member = tarfile.TarInfo("../outside.txt")
        member.size = 3
        packed.addfile(member, io.BytesIO(b"out"))
    with pytest.raises(BridgeError, match=r"climbing.tar contains an unsafe path \(\.\./outside.txt\) and was not unpacked\."):
        archives.unpack(tmp_path / "climbing.tar")
    with tarfile.open(tmp_path / "linked.tar", "w") as packed:
        link = tarfile.TarInfo("spectra")
        link.type, link.linkname = tarfile.SYMTYPE, str(tmp_path)
        packed.addfile(link)
        member = tarfile.TarInfo("kept.txt")
        member.size = 4
        packed.addfile(member, io.BytesIO(b"kept"))
    with archives.unpacked(tmp_path / "linked.tar") as held:   # a link is not made, so nothing is read through one
        assert held.name == "kept.txt" and [item.name for item in held.parent.iterdir()] == ["kept.txt"]
    monkeypatch.setattr(archives, "LIMIT_BYTES", 10)
    with pytest.raises(BridgeError, match="paper.zip unpacks to more than 0 GB and was not unpacked."):
        archives.unpack(tmp_path / "paper.zip")
    assert not list(unpacked.iterdir()) and not (tmp_path / "outside.txt").exists()


@pytest.mark.parametrize("program", ["hsqcdietgpsisp.2", "hsqcdiedetgpsisp.1", "hsqcetgpml", "HSQC-TOCSY", "gHSQCTOXY",
                                     "hmqc_noesy", "tocsy_hsqc"])
def test_a_one_bond_map_with_a_relay_is_not_read_as_the_one_bond_map(program):
    """Its relayed peaks would enter the C-H pairs as carbons that carry the proton."""
    assert experiment_kind(["1H", "13C"], program) is None


@pytest.mark.parametrize("program,kind", [("hsqcedetgpsisp2.3", "HSQC"), ("hsqcetgpsi", "HSQC"), ("hsqcad_auto.jxp", "HSQC"),
                                          ("gHSQCAD", "HSQC"), ("hmqcgpqf", "HMQC"), ("hmbcgplpndqf", "HMBC")])
def test_a_plain_one_bond_or_long_range_map_keeps_its_type(program, kind):
    assert experiment_kind(["1H", "13C"], program) == kind
