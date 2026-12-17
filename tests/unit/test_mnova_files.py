"""Mnova documents are written here from the layout described in adapters/mnova_files.py, then read back."""
import struct
import zlib

import imagecodecs
import numpy as np
import pytest

from reactionnmr.adapters.instrument_files import read_spectra
from reactionnmr.adapters.mnova_files import read_mnova
from reactionnmr.models import BridgeError

DECLARED = 24   # bits the codestream claims; Mnova claims 28, more than this encoder can write


def parameters(**values):
    lines = ["##TITLE= Parameter file, TopSpin 4.0.5", "##JCAMPDX= 5.0"]
    lines += [f"##${key}= " + (f"(0..{len(value) - 1})\n" + " ".join(map(str, value)) if isinstance(value, list) else
                                f"<{value}>" if isinstance(value, str) else str(value)) for key, value in values.items()]
    return zlib.compress("\n".join([*lines, "##END=", ""]).encode("latin-1"))


def procs(first_ppm, width_ppm, frequency, points, nucleus):
    return parameters(SI=points, OFFSET=first_ppm, SW_p=width_ppm * frequency, SF=frequency, AXNUC=nucleus)


def codestream(values):
    """Intensities as Mnova stores them: scaled to 0 .. 2**DECLARED with no level shift, in a stream that claims DECLARED bits."""
    low, high = float(values.min()), float(values.max())
    scaled = np.rint((values - low) / (high - low) * 2 ** DECLARED).astype(np.uint32) + 2 ** (DECLARED + 1)
    stream = bytearray(imagecodecs.jpeg2k_encode(np.atleast_2d(scaled), codecformat="j2k", bitspersample=DECLARED + 2, reversible=True))
    stream[42] = DECLARED - 1
    return struct.pack(">ff", low, high) + b"\x00\x00\xcc\xcc" + bytes(stream)


def axis_record(first_ppm, width_ppm, points, moved=0.0):
    """Where Mnova put the first and last points of an axis: an integer pair, the width, an integer, the two ends."""
    high = first_ppm + moved
    low = high - width_ppm * (points - 1) / points
    return struct.pack(">ii", 0, 28) + struct.pack(">d", high - low) + struct.pack(">i", 1) + struct.pack(">dd", low, high)


def title(name, number):
    return zlib.compress(f"\nCurrent Data Parameters\nNAME     {name}              \nEXPNO                 {number}\nPROCNO   1\n".encode())


def proton_item(name="XY-1", moved=0.0166, record=True, peaks=((7.26, 1.0), (3.69, 9.0)), points=4096):
    axis = 16.0 - np.arange(points) * 20.0 / points + moved
    values = sum(height * np.exp(-((axis - ppm) / .02) ** 2) for ppm, height in peaks) - .001
    acqus = parameters(NUC1="1H", PULPROG="zg45", SOLVENT="MeOD", TD=2 * points, SW_h=20.0 * 600.2, NS=16, D=[0, 2.5, 0.03], P=[10.75, 10.75],
                       DATE=1762634868)
    return ((axis_record(16.0, 20.0, points, moved) if record else b"") + b"\x00" * 40 + acqus + procs(16.0, 20.0, 600.2, points, "1H")
            + title(name, 1) + acqus + b"\x00" * 24 + codestream(values)), axis, values


def hsqc_item(columns=128, rows=64):
    proton = 10.0 - np.arange(columns) * 10.0 / columns
    carbon = 160.0 - np.arange(rows) * 160.0 / rows
    values = sum(height * np.exp(-((proton[None, :] - h) / .15) ** 2 - ((carbon[:, None] - c) / 4.0) ** 2)
                 for h, c, height in ((1.38, 31.4, 8.0), (3.36, 48.6, -3.0), (7.47, 125.6, 2.0)))
    acqus = parameters(NUC1="1H", PULPROG="hsqcedetgpsisp2.3", SOLVENT="CDCl3", TD=columns)
    acqu2s = parameters(NUC1="13C", PULPROG="hsqcedetgpsisp2.3", TD=rows)
    block = axis_record(160.0, 160.0, rows) + b"\x00" * 16 + axis_record(10.0, 10.0, columns)
    files = procs(10.0, 10.0, 600.2, columns, "1H") + procs(160.0, 160.0, 150.92, rows, "13C") + title("XY-1", 2) + acqus + acqu2s
    return block, files + b"\x00" * 24 + codestream(values), proton, carbon, values


def document(path, *items):
    path.write_bytes(b"Mestrelab Research S.L.\xf1" + b"\x00" * 64 + b"".join(items))
    return path


def test_a_spectrum_shown_twice_is_read_once_and_a_2d_spectrum_keeps_its_signs_and_both_scales(tmp_path):
    proton, _, _ = proton_item()
    trace, _, _ = proton_item(record=False)   # the 2D item's side trace: the same spectrum, with no axis record of its own
    block, hsqc, h_axis, c_axis, values = hsqc_item()
    spectra, skipped = read_spectra(document(tmp_path / "set.mnova", proton, block, trace, hsqc))
    assert [item["name"] for item in spectra] == ["XY-1/1 1H", "XY-1/2 HSQC"] and not skipped
    assert spectra[0]["processing"]["referenced_in_mnova"]   # the copy that carries Mnova's scale is the one kept
    # the acquisition settings, as the Bruker reader stores them: what decides whether integrals compare
    acquisition = spectra[0]["acquisition"]
    assert (acquisition["relaxation_delay_s"], acquisition["scans"], acquisition["pulse_program"]) == (2.5, 16, "zg45")
    assert acquisition["acquisition_time_s"] == pytest.approx(8192 / (2 * 20.0 * 600.2)) and acquisition["acquired_at"].startswith("2025-11-08")
    hsqc_read = spectra[1]
    assert hsqc_read["data"].shape == (64, 128) and [axis["isotope"] for axis in hsqc_read["axes"]] == ["1H", "13C"]
    np.testing.assert_allclose(hsqc_read["axes"][0]["values"], h_axis, atol=1e-9)
    np.testing.assert_allclose(hsqc_read["axes"][1]["values"], c_axis, atol=1e-9)
    row, column = np.unravel_index(np.argmin(hsqc_read["data"]), hsqc_read["data"].shape)   # the CH2 of an edited HSQC
    assert (h_axis[column], c_axis[row]) == pytest.approx((3.36, 48.6), abs=2.5) and hsqc_read["data"].min() == pytest.approx(values.min())


def test_a_31p_spectrum_is_read_on_the_scale_it_was_referenced_to(tmp_path):
    points = 4096
    axis = 100.0 - np.arange(points) * 300.0 / points
    values = np.exp(-((axis - 29.1) / .2) ** 2) - .001
    acqus = parameters(NUC1="31P", PULPROG="zgpg30", SOLVENT="CDCl3", TD=2 * points, SW_h=300.0 * 161.98, NS=64, D=[0, 2.0], P=[10.0, 10.0])
    item = (axis_record(100.0, 300.0, points) + b"\x00" * 40 + acqus + procs(100.0, 300.0, 161.98, points, "31P")
            + title("XY-1", 3) + acqus + b"\x00" * 24 + codestream(values))
    spectra, skipped = read_spectra(document(tmp_path / "phosphorus.mnova", item))
    assert [spectrum["name"] for spectrum in spectra] == ["XY-1/3 31P"] and not skipped
    read = spectra[0]["axes"][0]
    assert (read["isotope"], read["reference_compound"]) == ("31P", "H3PO4")
    assert read["values"][np.argmax(spectra[0]["data"])] == pytest.approx(29.1, abs=.1)


def test_data_topspin_converted_from_another_instrument_takes_nuclei_and_widths_from_the_acquisition(tmp_path):
    """Varian data converted by TopSpin: AXNUC 'off', procs stale, no acqu2s. Nuclei come from the acquisition channel at
    each axis's frequency, F2's record from the acquired width, F1's from the record Mnova writes right after F2's; a
    copy with stale procs and no record of its own is left out rather than read on a wrong scale."""
    columns, rows = 128, 64
    proton, carbon = 10.0 - np.arange(columns) * 10.0 / columns, 200.0 - np.arange(rows) * 200.0 / rows
    values = sum(np.exp(-((proton[None, :] - h) / .15) ** 2 - ((carbon[:, None] - c) / 4.0) ** 2) for h, c in ((1.09, 26.1), (7.30, 129.1)))
    acqus = parameters(NUC1="1H", NUC2="13C", SFO1=600.2, SFO2=150.93, BF1=600.2, SW=10.0, PULPROG="gHSQCAD", SOLVENT="CD2Cl2", TD=columns)
    stale = procs(8.5, 8.1, 600.2, 4096, "off") + procs(157.5, 165.1, 150.92, 2048, "off")
    hsqc = axis_record(10.0, 10.0, columns) + axis_record(200.0, 200.0, rows) + stale + acqus + b"\x00" * 24 + codestream(values)
    carbon_acqus = parameters(NUC1="13C", NUC2="1H", SFO1=150.93, SFO2=600.2, BF1=150.92, SW=200.0, PULPROG="zgpg30", TD=512)
    trace = procs(8.5, 32.0, 150.92, 4096, "off") + carbon_acqus + b"\x00" * 24 + codestream(np.linspace(0, 1, 256))
    spectra, skipped = read_mnova(document(tmp_path / "converted.mnova", trace, hsqc))
    assert [item["name"] for item in spectra] == ["converted spectrum 2 HSQC"] and spectra[0]["processing"]["referenced_in_mnova"]
    assert [axis["isotope"] for axis in spectra[0]["axes"]] == ["1H", "13C"]
    np.testing.assert_allclose(spectra[0]["axes"][0]["values"], proton, atol=1e-9)
    np.testing.assert_allclose(spectra[0]["axes"][1]["values"], carbon, atol=1e-9)
    assert len(skipped) == 1 and "converted spectrum 1 was left out" in skipped[0] and "ppm scale is unknown" in skipped[0]


def procpar(**values):
    """A Varian procpar as Mnova keeps it: per parameter a header line, then the count and the values, then enumerations."""
    lines = []
    for name, value in values.items():
        lines += [f"{name} 1 1 1e+18 -1e+18 0 2 1 0 1 64", f'1 "{value}"' if isinstance(value, str) else f"1 {value}", "0"]
    return zlib.compress("\n".join(lines).encode("latin-1"))


def test_varian_spectra_are_read_with_mnova_axes_and_spectra_keep_to_their_sample_folder(tmp_path):
    """A Varian ROESY (procpar, no Bruker files): F2 from sw / sfrq, F1 from the record 36 bytes on with sw1 in ppm of
    tn, so both axes 1H; its timepoint folder is the day it ran. A Bruker spectrum with no title block takes the
    sample folder and experiment TopSpin wrote in acqus, so spectra of one sample keep to one timepoint."""
    points = 64
    proton = 10.0 - np.arange(points) * 10.0 / points
    values = np.exp(-((proton[None, :] - 7.3) / .1) ** 2 - ((proton[:, None] - 4.6) / .1) ** 2) - np.exp(-((proton[None, :] - 4.6) / .1) ** 2 - ((proton[:, None] - 4.6) / .1) ** 2)
    roesy = (axis_record(10.0, 10.0, points) + axis_record(10.0, 10.0, points) + b"\x00" * 8
             + procpar(seqfil="ROESYAD", tn="H1", dn="C13", sfrq=600.0, dfrq=150.9, sw=6000.0, sw1=6000.0, solvent="cd2cl2",
                       time_run="20210930T151126", d1=1, at=0.3, nt=2) + b"\x00" * 24 + codestream(values))
    proton_item_, _, _ = proton_item()
    named = proton_item_.replace(title("XY-1", 1), b"").replace(
        parameters(NUC1="1H", PULPROG="zg45", SOLVENT="MeOD", TD=8192, SW_h=20.0 * 600.2, NS=16, D=[0, 2.5, 0.03], P=[10.75, 10.75], DATE=1762634868),
        zlib.compress(zlib.decompress(parameters(NUC1="1H", PULPROG="zg45", SOLVENT="MeOD", TD=8192, SW_h=20.0 * 600.2, NS=16,
                                                 D=[0, 2.5, 0.03], P=[10.75, 10.75], DATE=1762634868))
                      + b"\n$$ X:/data/nmr500/QRS20200115 XY-1 BF4/10/acqus\n"))
    spectra, skipped = read_mnova(document(tmp_path / "set.mnova", roesy, named))
    by_kind = {item["kind"]: item for item in spectra}
    assert set(by_kind) == {"ROESY", "1H"} and not skipped
    read = by_kind["ROESY"]
    assert [axis["isotope"] for axis in read["axes"]] == ["1H", "1H"] and read["solvent"] == "CD2Cl2"
    np.testing.assert_allclose(read["axes"][0]["values"], proton, atol=1e-9)
    np.testing.assert_allclose(read["axes"][1]["values"], proton, atol=1e-9)
    assert read["data"].min() < 0 < read["data"].max()   # an ROE peak and the diagonal keep their opposite signs
    assert read["source_name"] == "Varian 2021-09-30/1" and read["acquisition"]["acquired_at"].startswith("2021-09-30")
    assert by_kind["1H"]["source_name"] == "QRS20200115 XY-1 BF4/10"


def test_documents_that_cannot_be_read_say_what_to_export_instead(tmp_path):
    (tmp_path / "other.mnova").write_bytes(b"not an Mnova document")
    with pytest.raises(BridgeError, match="other.mnova is not an Mnova document this app can read. In Mnova, save each spectrum as JCAMP-DX"):
        read_mnova(tmp_path / "other.mnova")
    varian = document(tmp_path / "varian.mnova", b"\x00" * 30 + codestream(np.linspace(0, 1, 256)))   # points, no Bruker files
    with pytest.raises(BridgeError, match="carries neither Bruker nor Varian parameter files"):
        read_mnova(varian)
    with pytest.raises(BridgeError, match="empty.mnova holds no processed spectrum"):
        read_mnova(document(tmp_path / "empty.mnova"))
