"""Varian/Agilent, JEOL and Spinsolve data are made here from the format descriptions.

Each reader was checked on real instrument files; those files are not in the repository.
"""
import struct

import nmrglue
import numpy as np
import pytest

from reactionnmr.adapters.instrument_files import _jeol_group_delay, read_jeol, read_spectra, read_spinsolve, read_varian
from reactionnmr.analysis import AnalysisController
from reactionnmr.models import BridgeError
from reactionnmr.store import Store


def procpar(folder, **values):
    """VnmrJ's parameter file: per parameter a header line, the values, and a line of enumerated values (none here)."""
    lines = []
    for name, value in values.items():
        text = isinstance(value, str)
        lines += [f"{name} {2 if text else 1} {2 if text else 1} 8 0 0 2 1 0 1 64", f'1 "{value}"' if text else f"1 {value}", "0 "]
    (folder / "procpar").write_text("\n".join(lines) + "\n", encoding="ascii")


def varian(folder, peaks_ppm, *, nucleus="H1", sequence="s2pul", points=8192, frequency=399.76, width_ppm=16.0, right_ppm=-2.0,
           phase_error=40.0, blocks=1):
    """A raw FID as VnmrJ stores it; a signal at higher ppm turns the opposite way to Bruker's convention."""
    folder.mkdir(parents=True)
    width, centre = width_ppm * frequency, right_ppm + width_ppm / 2
    time_s = np.arange(points) / width
    signal = sum(np.exp(-2j * np.pi * (ppm - centre) * frequency * time_s - time_s / .3) for ppm in peaks_ppm)
    signal = (1e4 * signal * np.exp(-1j * np.deg2rad(phase_error))).astype("complex64")
    data = signal if blocks == 1 else np.tile(signal, (blocks, 1))
    described = {"ndim": data.ndim, **{axis: {"size": size, "complex": True, "encoding": "states" if data.ndim == 2 and axis == 0 else "direct",
                                             "sw": width, "obs": frequency, "car": 0.0, "label": nucleus, "time": True, "freq": False}
                                      for axis, size in enumerate(data.shape)}}
    nmrglue.varian.write(str(folder), nmrglue.varian.create_dic(described), data, overwrite=True)
    # rfl is the distance of the reference line from the right-hand edge, rfp the frequency given to that line.
    procpar(folder, sfrq=frequency + .002, reffrq=frequency, sw=width, tn=nucleus, seqfil=sequence, solvent="cdcl3",
            rfl=-right_ppm * frequency, rfp=0, np=2 * points)


def test_varian_data_that_is_not_one_proton_carbon_fluorine_or_phosphorus_fid_is_left_out_with_what_to_export(tmp_path):
    varian(tmp_path / "gCOSY_01.fid", [7.26], sequence="gCOSY", blocks=4)
    with pytest.raises(BridgeError, match="gCOSY_01 was left out: it holds 2D or arrayed Varian/Agilent data.*Export the processed spectrum"):
        read_varian(tmp_path / "gCOSY_01.fid")
    varian(tmp_path / "BORON_01.fid", [10.0], nucleus="B11")
    with pytest.raises(BridgeError, match="a raw B11 FID with pulse sequence 's2pul' is not transformed here"):
        read_varian(tmp_path / "BORON_01.fid")
    varian(tmp_path / "PHOSPHORUS_01.fid", [29.1, -144.0], nucleus="P31", frequency=161.83, width_ppm=300., right_ppm=-200.)
    spectrum = read_varian(tmp_path / "PHOSPHORUS_01.fid")   # transformed here, with its own window
    axis, data = spectrum["axes"][0]["values"], spectrum["data"]
    assert spectrum["kind"] == "31P" and spectrum["processing"]["line_broadening_hz"] == 1.0
    assert spectrum["axes"][0]["reference_compound"] == "H3PO4"
    assert [axis[np.argmax(np.where(side, data, 0))] for side in (axis > 0, axis < 0)] == pytest.approx([29.1, -144.0], abs=.05)
    (tmp_path / "broken.fid").mkdir()
    (tmp_path / "broken.fid" / "procpar").write_text("not a procpar", encoding="ascii")
    with pytest.raises(BridgeError, match="broken could not be read as Varian/Agilent data"):
        read_varian(tmp_path / "broken.fid")


def spinsolve(folder, peaks_ppm, *, name="spectrum.1d", points=4096, nucleus="1H", height=1.0):
    """A Spinsolve folder: text parameters, and a spectrum file of a 32-byte header, the ppm axis, then (real, imaginary) pairs."""
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "acqu.par").write_text(f'b1Freq = 43.57\nrxChannel = "{nucleus}"\nSolvent = "CDCl3"\nProtocol = "1D PROTON"\n'
                                     'bandwidth = 5\nlowestFrequency = -1500.0\n', encoding="utf-8")
    axis = np.linspace(-10, 20, points).astype("<f4")
    real = sum(height * np.exp(-((axis - ppm) / .1) ** 2) for ppm in peaks_ppm).astype("<f4")
    pairs = np.column_stack([real, np.zeros(points, dtype="<f4")]).ravel()
    (folder / name).write_bytes(struct.pack("<8i", 0, 0, 1, 504, points, 1, 1, 1) + axis.tobytes() + pairs.tobytes())
    return axis


def test_a_spinsolve_folder_gives_the_spectrum_as_processed_there_on_its_own_ppm_axis(tmp_path):
    axis = spinsolve(tmp_path / "ethanol", [1.2, 3.7])
    spinsolve(tmp_path / "ethanol", [1.2, 3.7], name="spectrum_processed.1d", height=2.0)   # preferred to the plain transform
    spectrum = read_spinsolve(tmp_path / "ethanol")
    assert (spectrum["kind"], spectrum["name"], spectrum["solvent"]) == ("1H", "ethanol 1H", "CDCl3")
    assert spectrum["axes"][0]["frequency_mhz"] == 43.57 and spectrum["processing"]["source"] == "Magritek Spinsolve spectrum_processed.1d"
    np.testing.assert_allclose(spectrum["axes"][0]["values"], axis)
    assert spectrum["data"].max() == pytest.approx(2.0, rel=.01)
    assert spectrum["data"][np.argmin(np.abs(axis - 1.2))] == pytest.approx(2.0, rel=.01) and abs(spectrum["data"][np.argmin(np.abs(axis - 8.0))]) < 1e-6
    (tmp_path / "raw").mkdir()
    (tmp_path / "raw" / "acqu.par").write_text('rxChannel = "1H"\n', encoding="utf-8")
    (tmp_path / "raw" / "data.1d").write_bytes(b"\0" * 64)
    with pytest.raises(BridgeError, match="raw was left out: it holds a Spinsolve FID but no transformed spectrum"):
        read_spinsolve(tmp_path / "raw")
    spinsolve(tmp_path / "boron", [5.0], nucleus="11B")
    with pytest.raises(BridgeError, match="boron is a 11B spectrum; this app reads 1H, 13C, 19F and 31P"):
        read_spinsolve(tmp_path / "boron")
    spinsolve(tmp_path / "phosphorus", [5.0], nucleus="31P")
    assert read_spinsolve(tmp_path / "phosphorus")["kind"] == "31P"


def test_a_sample_folder_of_either_vendor_is_added_and_the_spinsolve_spectrum_carries_a_caution(tmp_path):
    varian(tmp_path / "sample" / "PROTON_01.fid", [7.26])
    spinsolve(tmp_path / "sample" / "benchtop", [1.2])
    spectra, notes = read_spectra(tmp_path / "sample")
    assert [item["name"] for item in spectra] == ["PROTON_01 1H", "benchtop 1H"]
    assert len(notes) == 1 and notes[0].startswith("benchtop was read with the Spinsolve reader, which has not yet read a spectrum file")
    assert "compare a peak you know with its expected shift" in notes[0]
    assert [item["name"] for item in read_spectra(tmp_path / "sample" / "PROTON_01.fid" / "fid")[0]] == ["PROTON_01 1H"]   # the fid file itself
    with Store(tmp_path / "project.rnmr") as store:
        result = AnalysisController(store).import_path(tmp_path / "sample")
        assert len(result["experiment_ids"]) == 2 and len(result["notes"]) == 1
        assert [item["eligibility"] for item in store.list("experiment")] == ["scoring", "scoring"]


def test_spinsolve_expert_parameter_names_are_understood(tmp_path):
    spinsolve(tmp_path / "expert", [1.2])   # the Expert software writes nucleus and experiment, not Solvent and Protocol
    (tmp_path / "expert" / "acqu.par").write_text('b1Freq = 80.4878\nnucleus = "1H"\nexperiment = "Proton"\nbandwidth = 5\n', encoding="utf-8")
    spectrum = read_spinsolve(tmp_path / "expert")
    assert (spectrum["kind"], spectrum["solvent"], spectrum["processing"]["pulse_program"]) == ("1H", None, "Proton")


def jeol(monkeypatch, peaks_ppm, *, lead=19, domain="1H", experiment="single_pulse_dec", dimensions=1, unit="second",
         points=8192, frequency=399.78, width=10016.0, carrier_ppm=9.0):
    """What nmrglue returns for a JEOL file: the FID starts ``lead`` points late, behind the digital filter's build-up."""
    time_s = np.arange(points) / width
    signal = sum(np.exp(2j * np.pi * (ppm - carrier_ppm) * frequency * time_s - time_s / .3) for ppm in peaks_ppm) * np.exp(.6j)
    fid = np.concatenate([np.zeros(lead, dtype=complex), signal[:points - lead]])
    contents = {"header": {"data_dimension_number": dimensions, "units": [("none", 1, unit)]},
                "parameters": {"x_domain": domain, "experiment": experiment, "x_freq": frequency * 1e6, "x_sweep": width,
                               "x_offset": carrier_ppm, "solvent": "DMSO-D6", "digital_filter": "TRUE", "orders": "25473", "factors": "82"}}
    monkeypatch.setattr(nmrglue.jeol, "read", lambda path: (contents, fid if unit == "second" else fid.real))


def test_a_raw_jeol_fid_loses_its_filter_delay_and_lands_on_deltas_scale(tmp_path, monkeypatch):
    assert _jeol_group_delay("25473", "82") == pytest.approx(19.65625)   # stages of order 54 and 73, decimating by 8 and 2
    jeol(monkeypatch, [12.56, 2.46])
    path = tmp_path / "Rutin_1H.jdf"
    path.write_bytes(b"JEOL.NMR")
    spectrum = read_spectra(path)[0][0]
    axis, data = spectrum["axes"][0]["values"], spectrum["data"]
    assert (spectrum["kind"], spectrum["name"], spectrum["solvent"]) == ("1H", "Rutin_1H 1H", "DMSO-D6")
    assert spectrum["axes"][0]["reference_convention"] == "TMS scale, as referenced in JEOL Delta"
    assert axis[0] == pytest.approx(9.0 + 10016.0 / 399.78 / 2 - 10016.0 / 399.78 / 16384) and len(data) == 16384
    tops = [axis[np.argmax(np.where(side, data, 0))] for side in (axis < 6, axis > 6)]
    assert tops == pytest.approx([2.46, 12.56], abs=.003) and data.min() > -.1 * data.max()   # not mirrored about 9 ppm, phased


def test_the_jeol_filter_delay_is_taken_off_as_phase_so_the_ends_stay_level(tmp_path, monkeypatch):
    """The FID as the filter gives it: band-limited, time zero 19.66 points in, its build-up before. Dropping the
    19 whole points (the earlier rule) left ACME 238 degrees of first order and the ends off the middle's level."""
    points, width, frequency, carrier = 8192, 10016.0, 399.78, 9.0
    time_s = np.arange(4 * points) / width
    signal = sum(height * np.exp(2j * np.pi * (ppm - carrier) * frequency * time_s - time_s / .3)
                 for ppm, height in ((12.56, 1.), (7.26, 3.), (2.46, 2.))) * np.exp(.6j)
    turns = np.fft.fftfreq(4 * points) * 4 * points
    fid = np.fft.ifft(np.fft.fft(signal) * np.exp(-2j * np.pi * turns * 19.65625 / (4 * points)))[:points]
    contents = {"header": {"data_dimension_number": 1, "units": [("none", 1, "second")]},
                "parameters": {"x_domain": "1H", "experiment": "single_pulse_dec", "x_freq": frequency * 1e6, "x_sweep": width,
                               "x_offset": carrier, "solvent": "CHLOROFORM-D", "digital_filter": "TRUE", "orders": "25473", "factors": "82"}}
    monkeypatch.setattr(nmrglue.jeol, "read", lambda path: (contents, fid))
    path = tmp_path / "proton.jdf"
    path.write_bytes(b"JEOL.NMR")
    spectrum = read_jeol(path)
    data = spectrum["data"] / spectrum["data"].max()
    tenth = len(data) // 10
    middle = np.median(data[len(data) // 2 - tenth // 2:len(data) // 2 + tenth // 2])
    assert abs(spectrum["processing"]["automatic_phase_degrees"][1]) < 30
    assert max(abs(np.median(data[:tenth]) - middle), abs(np.median(data[-tenth:]) - middle)) < 4e-5


def test_jeol_files_that_are_not_raw_data_are_left_out_with_what_to_export(tmp_path, monkeypatch):
    path = tmp_path / "proton.jdf"
    path.write_bytes(b"JEOL.NMR")
    jeol(monkeypatch, [7.0], unit="ppm")
    with pytest.raises(BridgeError, match="proton was left out: it holds 1D data already processed in Delta, and only raw data "
                                          r"\(the .jdf as acquired\) are read.*Export the processed spectrum from Delta or Mnova as JCAMP-DX"):
        read_jeol(path)
    jeol(monkeypatch, [7.0], domain="Boron11")
    with pytest.raises(BridgeError, match="a raw Boron11 FID from experiment 'single_pulse_dec' is not transformed here"):
        read_jeol(path)
    jeol(monkeypatch, [29.1], domain="Phosphorus31", frequency=161.83, width=48000., carrier_ppm=0.)
    spectrum = read_jeol(path)   # a raw 31P FID is transformed here
    axis = spectrum["axes"][0]["values"]
    assert spectrum["kind"] == "31P" and axis[np.argmax(spectrum["data"])] == pytest.approx(29.1, abs=.05)


def jeol_2d(monkeypatch, peaks, *, types=("complex", "complex"), experiment="hsqcad_auto.jxp", sampling="Linear"):
    """Raw 2D JEOL data as nmrglue returns them, 400 MHz 1H x 100.5 MHz 13C. ``peaks`` are (1H ppm, 13C ppm, height).
    Hypercomplex (States): cosine and sine increments alternate. "real_complex" (gradient-selected magnitude): one
    complex FID per increment, its F1 modulation running the other way, as the instrument data showed."""
    x_freq, y_freq, x_width, y_width, x_carrier, y_carrier = 399.78, 100.525, 7494.0, 17100.0, 5.0, 85.0
    t2 = (np.arange(512) - 19.65625) / x_width   # time zero lies 19.66 points in, behind the digital filter
    t1 = np.arange(64) / y_width

    def f2(ppm):
        return np.where(t2 >= 0, np.exp(2j * np.pi * (ppm - x_carrier) * x_freq * t2 - t2 / .1), 0) * np.exp(1.1j)   # receiver phase

    def f1(ppm, part):
        angle = 2 * np.pi * (ppm - y_carrier) * y_freq * t1
        return {"cos": np.cos(angle), "sin": np.sin(angle), "magnitude": np.exp(-1j * angle)}[part] * np.exp(-t1 / .02)
    parts = ("cos", "sin") if types[0] == "complex" else ("magnitude",)
    fid = np.array([sum(height * f1(c, part)[k] * f2(h) for h, c, height in peaks) for k in range(64) for part in parts])
    contents = {"header": {"data_dimension_number": 2, "units": [("none", 1, "second")] * 2, "data_axis_type": list(types)},
                "parameters": {"x_domain": "Proton", "y_domain": "Carbon13", "experiment": experiment, "sampling": sampling,
                               "x_freq": x_freq * 1e6, "y_freq": y_freq * 1e6, "x_sweep": x_width, "y_sweep": y_width,
                               "x_offset": x_carrier, "y_offset": y_carrier, "solvent": "METHANOL-D4",
                               "digital_filter": "TRUE", "orders": "25473", "factors": "82"}}
    monkeypatch.setattr(nmrglue.jeol, "read", lambda path: (contents, fid))


def tallest(spectrum, h, c):
    (f2, f1), data = (axis["values"] for axis in spectrum["axes"]), spectrum["data"]
    window = data[np.ix_(np.abs(f1 - c) < 4, np.abs(f2 - h) < .1)]
    return window.flat[np.argmax(np.abs(window))] / np.abs(data).max()


def test_raw_2d_jeol_data_are_transformed_on_deltas_scale_with_edited_hsqc_signs(tmp_path, monkeypatch):
    path = tmp_path / "fraction_HSQC.jdf"
    path.write_bytes(b"JEOL.NMR")
    jeol_2d(monkeypatch, [(7.13, 130.4, 1.0), (3.75, 55.6, .8), (3.18, 40.8, -.6)])   # two CH positive, one CH2 negative
    spectrum = read_spectra(path)[0][0]
    assert (spectrum["kind"], spectrum["name"], spectrum["processing"]["signed"]) == ("HSQC", "fraction_HSQC HSQC", True)
    assert [axis["isotope"] for axis in spectrum["axes"]] == ["1H", "13C"]
    assert tallest(spectrum, 7.13, 130.4) > .8 and tallest(spectrum, 3.75, 55.6) > .6 and tallest(spectrum, 3.18, 40.8) < -.4
    assert abs(tallest(spectrum, 7.13, 85 - (130.4 - 85))) < .1   # not mirrored about the 13C carrier

    jeol_2d(monkeypatch, [(3.72, 158.2, 1.0), (7.67, 165.2, .6)], types=("real_complex", "real_complex"), experiment="hmbc.jxp")
    hmbc = read_jeol(path)
    assert (hmbc["kind"], hmbc["processing"]["signed"]) == ("HMBC", False) and hmbc["data"].min() >= 0
    assert tallest(hmbc, 3.72, 158.2) > .8 and tallest(hmbc, 7.67, 165.2) > .4 and tallest(hmbc, 3.72, 85 - (158.2 - 85)) < .1


def test_raw_2d_jeol_data_of_a_kind_not_transformed_here_say_what_to_add_instead(tmp_path, monkeypatch):
    path = tmp_path / "noesy.jdf"
    path.write_bytes(b"JEOL.NMR")
    jeol_2d(monkeypatch, [(7.0, 130.0, 1.0)], sampling="Non Uniform")
    with pytest.raises(BridgeError, match="non-uniformly sampled raw 2D JEOL data.*Process it in Delta or Mnova and add the spectrum as JCAMP-DX"):
        read_jeol(path)
    jeol_2d(monkeypatch, [(7.0, 130.0, 1.0)], types=("complex", "real"))
    with pytest.raises(BridgeError, match="acquired as complex / real, which is not transformed here"):
        read_jeol(path)
