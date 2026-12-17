"""Raw 2D Bruker experiments are written here from the conventions in adapters/bruker_2d.py, then transformed.

The conventions themselves were checked against TopSpin on real data; these tests
hold the reader to them.
"""
import numpy as np
import pytest

from reactionnmr.adapters.bruker_2d import read_bruker_2d
from reactionnmr.adapters.instrument_files import read_spectra
from reactionnmr.models import BridgeError

PROTON, CARBON = 600.2, 150.92


def parameters(path, **values):
    lines = ["##TITLE= Parameter file", "##JCAMPDX= 5.0", "##DATATYPE= Parameter Values"]
    lines += [f"##${key}= {f'<{value}>' if isinstance(value, str) else value}" for key, value in values.items()]
    path.write_text("\n".join([*lines, "##END=", ""]), encoding="utf-8")


def raw_2d(experiment, peaks, *, pulse_program, mode, indirect=("1H", PROTON, 10.0, 5.0), points=256, grid=64, sampled=None,
           phase_sensitive=False):
    """A raw 2D experiment: ``peaks`` are (F2 ppm, F1 ppm, height); ``sampled`` lists the increments kept (None: all)."""
    nucleus, base, width_ppm, centre_ppm = indirect
    (experiment / "pdata" / "1").mkdir(parents=True)
    width2, width1 = 10.0 * PROTON, width_ppm * base
    t2, t1 = np.arange(points) / width2, np.arange(grid) / width1
    kept = np.arange(grid) if sampled is None else np.asarray(sampled)
    fids = []
    for increment in kept:
        direct = [height * np.exp(2j * np.pi * (f2 - 5.0) * PROTON * t2 - t2 / .08) for f2, _, height in peaks]
        turns = [-2 * np.pi * (f1 - centre_ppm) * base * t1[increment] for _, f1, _ in peaks]
        fade = np.exp(-t1[increment] / .01)
        if mode == 6:   # echo, then anti-echo: the two pathways turn in opposite senses during t1
            fids.append(sum(-.5j * d * np.exp(1j * turn) for d, turn in zip(direct, turns)) * fade)
            fids.append(sum(-.5j * d * np.exp(-1j * turn) for d, turn in zip(direct, turns)) * fade)
        else:
            fids.append(sum(d * np.exp(1j * turn) for d, turn in zip(direct, turns)) * fade)
    ser = 1e5 * np.array(fids)
    np.column_stack([ser.real.ravel(), ser.imag.ravel()]).astype("<i4").tofile(experiment / "ser")
    parameters(experiment / "acqus", NUC1="1H", SOLVENT="CDCl3", PULPROG=pulse_program, BYTORDA=0, DTYPA=0, TD=2 * points,
               SW_h=width2, BF1=PROTON, SFO1=PROTON + 5.0 * PROTON * 1e-6, O1=5.0 * PROTON, DECIM=1, DSPFVS=20, GRPDLY=-1.0,
               AQ_mod=3, FnTYPE=0 if sampled is None else 2)
    parameters(experiment / "acqu2s", NUC1=nucleus, TD=len(fids), SW_h=width1, BF1=base, SFO1=base + centre_ppm * base * 1e-6,
               FnMODE=mode, NusTD=grid * (2 if mode == 6 else 1))
    parameters(experiment / "pdata" / "1" / "procs", SI=points, WDW=4, SSB=2, PH_mod=1 if phase_sensitive else 0, PHC0=0, PHC1=0)
    parameters(experiment / "pdata" / "1" / "proc2s", SI=4 * grid, WDW=4, SSB=2, PH_mod=1 if phase_sensitive else 2)
    if sampled is not None:
        (experiment / "nuslist").write_text("\n".join(str(value) for value in kept) + "\n", encoding="utf-8")
    return experiment


def strongest(spectrum, sign=1):
    data = sign * spectrum["data"]
    row, column = np.unravel_index(np.argmax(data), data.shape)
    return spectrum["axes"][0]["values"][column], spectrum["axes"][1]["values"][row]


def test_a_uniformly_sampled_magnitude_cosy_puts_diagonal_and_cross_peaks_at_their_shifts(tmp_path):
    experiment = raw_2d(tmp_path / "sample" / "3", [(7.2, 7.2, 3.0), (7.2, 2.5, 1.0), (2.5, 2.5, 2.0), (2.5, 7.2, 1.0)],
                        pulse_program="cosygpppqf", mode=1)
    spectrum = read_bruker_2d(experiment, experiment / "pdata" / "1")
    assert (spectrum["kind"], spectrum["name"], spectrum["solvent"]) == ("COSY", "sample/3 COSY", "CDCl3")
    assert spectrum["data"].shape == (256, 256) and spectrum["data"].min() >= 0 and not spectrum["processing"]["signed"]
    assert [axis["values"][0] for axis in spectrum["axes"]] == pytest.approx([10.0, 10.0])   # carrier at 5 ppm, 10 ppm wide
    assert strongest(spectrum) == pytest.approx((7.2, 7.2), abs=.05)
    data, proton = spectrum["data"], spectrum["axes"][0]["values"]
    cross = data[np.argmin(np.abs(spectrum["axes"][1]["values"] - 2.5)), np.argmin(np.abs(proton - 7.2))]
    empty = data[np.argmin(np.abs(spectrum["axes"][1]["values"] - 4.8)), np.argmin(np.abs(proton - 7.2))]
    assert cross > 20 * empty and spectrum["processing"]["increments_reconstructed"] == 0
    assert "no reference correction" in spectrum["axes"][0]["reference_convention"]


def test_a_non_uniformly_sampled_edited_hsqc_is_reconstructed_with_its_peaks_and_signs(tmp_path):
    peaks = [(1.4, 31.0, 4.0), (3.4, 48.0, -3.0), (7.5, 126.0, 2.0)]   # CH3, CH2 (negative), aromatic CH
    carbon = ("13C", CARBON, 160.0, 80.0)
    schedule = sorted(np.random.default_rng(7).choice(np.arange(1, 128), size=31, replace=False).tolist() + [0])   # a quarter
    full = raw_2d(tmp_path / "full" / "4", peaks, pulse_program="hsqcedetgpsisp2.3", mode=6, indirect=carbon, grid=128,
                  phase_sensitive=True)
    raw_2d(tmp_path / "thin" / "4", peaks, pulse_program="hsqcedetgpsisp2.3", mode=6, indirect=carbon, grid=128,
                  phase_sensitive=True, sampled=schedule)
    complete = read_bruker_2d(full, full / "pdata" / "1")
    found, notes = read_spectra(tmp_path / "thin")   # through the sample folder, with no processed data present
    spectrum = found[0]
    assert notes == ["thin/4 was transformed here from raw data in which 32 of 128 increments were sampled: peak positions and "
                     "signs can be relied on, peak heights less than in a spectrum processed in TopSpin."]
    assert spectrum["kind"] == "HSQC" and [axis["isotope"] for axis in spectrum["axes"]] == ["1H", "13C"]
    assert spectrum["data"].shape == complete["data"].shape == (512, 256) and spectrum["processing"]["signed"]
    assert (spectrum["processing"]["increments_sampled"], spectrum["processing"]["increments_reconstructed"]) == (32, 96)
    assert strongest(complete) == pytest.approx((1.4, 31.0), abs=.6) and strongest(complete, -1) == pytest.approx((3.4, 48.0), abs=.6)
    assert strongest(spectrum) == pytest.approx((1.4, 31.0), abs=.6) and strongest(spectrum, -1) == pytest.approx((3.4, 48.0), abs=.6)
    # Heights are not kept: with a quarter of the increments the CH2 comes out at about three quarters of its size.
    assert .6 < spectrum["data"].min() / complete["data"].min() < 1.05 and .75 < spectrum["data"].max() / complete["data"].max() < 1.05
    assert np.corrcoef(spectrum["data"].ravel(), complete["data"].ravel())[0, 1] > .95
    assert spectrum["axes"][1]["values"][0] == pytest.approx(160.0) and spectrum["axes"][1]["frequency_mhz"] == CARBON


def test_raw_2d_data_of_another_acquisition_mode_or_experiment_is_refused_with_what_to_do(tmp_path):
    states = raw_2d(tmp_path / "sample" / "7", [(7.2, 7.2, 1.0)], pulse_program="noesygpphpp", mode=3)   # States-TPPI
    with pytest.raises(BridgeError, match="sample/7 holds only raw 2D data of a kind this app does not transform .*acquisition mode 3.*"
                                          "Process it in TopSpin or Mnova first"):
        read_bruker_2d(states, states / "pdata" / "1")
    unknown = raw_2d(tmp_path / "sample" / "8", [(7.2, 7.2, 1.0)], pulse_program="selfmade2d", mode=1)
    with pytest.raises(BridgeError, match="pulse program 'selfmade2d'"):
        read_bruker_2d(unknown, unknown / "pdata" / "1")
