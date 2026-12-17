"""A raw 2D Bruker experiment (``ser``) transformed here, including non-uniformly sampled data.

Used only where TopSpin's processed spectrum (``2rr``) is absent. The conventions below were found
by comparing with TopSpin's own spectra of 28 non-uniformly sampled experiments (COSY ``cosygpppqf``,
edited HSQC ``hsqcedetgpsisp2.3``, HMBC ``hmbcetgpl3nd``; 600 MHz, 12.5 % of the increments
sampled) and of two uniformly sampled ones (COSY ``cosygpqf``, edited HSQC ``hsqcedetgpsp.3``;
500 MHz, TopSpin 2.1); other pulse programs, and the States and TPPI acquisition modes, are not
transformed.

- F2: the window named in ``procs`` is applied, the FID is zero-filled to ``SI`` and transformed;
  a phase-sensitive experiment is phased with ``PHC0`` and ``PHC1`` from ``procs`` (the values the
  parameter set or the operator left there) plus 360 degrees per point of the digital filter's
  delay ``GRPDLY``. Cutting the delayed points off instead (nmrglue's ``remove_digital_filter``)
  was one point out for a non-integer delay (67.98) and needed another 360 degrees to match TopSpin.
  A magnitude experiment has its delayed points cut off: with them left in, a third of TopSpin's
  strongest COSY peaks were no longer among the transform's.
- F1 series: in QF mode each increment is one complex point; in echo/anti-echo mode each pair
  (a, b) gives the point Re(a - b) + i Re(i (a + b)).
- Increments that were not sampled are filled in by iterative soft thresholding (``reconstruct``).
- F1: window from ``proc2s``, transform; magnitude where ``proc2s`` says so, else the absorptive part.
- The ppm scales are measured from the spectrometer's base frequencies; no reference correction
  (TopSpin's SR) is known for raw data.
"""
from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np

from ..models import BridgeError

QF, ECHO_ANTIECHO = 1, 6   # FnMODE of the indirect dimension
ROUNDS, DECAY = 400, .98   # of the reconstruction: the threshold falls to 0.98**400 = 0.03 % of each column's tallest point
PROCESS_FIRST = "Process it in TopSpin or Mnova first."


def reconstruct(measured: np.ndarray, positions: np.ndarray, size: int) -> np.ndarray:
    """Fill in the increments that were not sampled, for every F2 point at once.

    ``measured`` holds the sampled increments (rows) at grid ``positions``; the result has ``size`` rows.
    Iterative soft thresholding (Stern, Donoho and Hoch 2007; Hyberts et al. 2012): the transform of what is
    not yet explained is cut at a threshold that falls by 2 % per round, what stands above it is moved into
    the spectrum, and the sampled points are compared again. The measured increments are kept as measured.

    Positions and signs of peaks come out as in the fully sampled spectrum; heights do not, and the fewer
    increments were sampled the less. On a made-up edited HSQC the tallest peak came out at 0.87 of its
    height with a quarter of the increments and 0.96 with half; a peak a tenth as tall as another at the
    same F2 shift came out at 0.30 and 0.86 of its own height. More rounds do not change this.
    """
    from scipy import fft

    measured = measured.astype(np.complex64)
    found = np.zeros((size, measured.shape[1]), dtype=np.complex64)
    residual = np.zeros_like(found)
    residual[positions] = measured
    cut = None
    for _ in range(ROUNDS):
        spectrum = fft.fft(residual, axis=0, workers=-1)   # deliberately not scaled up for the missing points: that step can diverge
        height = np.abs(spectrum)
        top = DECAY * height.max(axis=0, keepdims=True)
        cut = top if cut is None else np.minimum(DECAY * cut, top)
        found += np.where(height > cut, spectrum * (1 - cut / np.maximum(height, 1e-30)), 0)
        residual[:] = 0
        residual[positions] = measured - fft.ifft(found, axis=0, workers=-1)[positions]
    full = fft.ifft(found, axis=0, workers=-1)
    full[positions] = measured
    return full


def _window(points: int, parameters: dict) -> np.ndarray:
    """TopSpin's sine (WDW 3) or squared sine (WDW 4) bell with its shift SSB; any other setting gives no window."""
    kind, shift = int(parameters.get("WDW", 0)), float(parameters.get("SSB", 0))
    if kind not in (3, 4):
        return np.ones(points)
    start = 1.0 / shift if shift >= 2 else 0.0
    bell = np.sin(np.pi * start + np.pi * (1 - start) * np.arange(points) / points)
    return bell ** 2 if kind == 4 else bell


def read_bruker_2d(experiment: Path, pdata: Path) -> dict:
    """A raw 2D experiment, with the processing parameters in ``pdata``, as a payload for ``AnalysisController.add_experiment``."""
    import nmrglue

    from .instrument_files import READ_ERRORS, SOLVENTS, _acquisition, _axis_record, experiment_kind

    label = f"{experiment.parent.name}/{experiment.name}"
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            parameters, ser = nmrglue.bruker.read(str(experiment))
            processing = nmrglue.bruker.read_procs_file(str(pdata))
        acqus, acqu2s = parameters["acqus"], parameters["acqu2s"]
        procs, proc2s = processing["procs"], processing["proc2s"]
        nuclei = [str(acqus.get("NUC1", "")).strip("<>"), str(acqu2s.get("NUC1", "")).strip("<>")]
        pulse_program = str(acqus.get("PULPROG", "")).strip("<>")
        kind = experiment_kind(nuclei, pulse_program)
        mode = int(acqu2s.get("FnMODE", 0))
        if ser.ndim != 2 or kind is None or mode not in (QF, ECHO_ANTIECHO):
            raise BridgeError(f"{label} holds only raw 2D data of a kind this app does not transform (pulse program "
                              f"'{pulse_program or 'unknown'}', acquisition mode {mode}). {PROCESS_FIRST}")
        columns = int(procs["SI"])
        phased = int(procs.get("PH_mod", 0)) == 1
        delay = float(acqus.get("GRPDLY", -1))   # points the digital filter puts before the FID; absent on old consoles
        ramp = phased and delay > 0   # the delay is then undone as a first-order phase, which is exact for any delay
        if ramp:
            fid = ser * _window(ser.shape[1], procs)
        else:   # a magnitude spectrum has no phase to put it in; here cutting the delayed points off matched TopSpin better
            fid = nmrglue.bruker.remove_digital_filter(parameters, ser)
            fid = fid * _window(fid.shape[1], procs)
            fid[:, 0] *= .5   # the first point of a FID counts half in a discrete Fourier transform
        half = nmrglue.proc_base.rev(nmrglue.proc_base.fft(nmrglue.proc_base.zf_size(fid, columns)))
        half = np.roll(half, 1, axis=1)   # puts the carrier on the point where TopSpin has it
        if phased:
            half = nmrglue.proc_base.ps(half, p0=float(procs["PHC0"]), p1=float(procs["PHC1"]) + (360.0 * delay if ramp else 0),
                                        inv=True)
        if mode == ECHO_ANTIECHO:
            first, second = half[0::2], half[1::2][:len(half[0::2])]
            series = (first[:len(second)] - second).real + 1j * (1j * (first[:len(second)] + second)).real
        else:
            series = half
        schedule = experiment / "nuslist"
        sampled = int(acqus.get("FnTYPE", 0)) == 2 and schedule.exists()
        grid = len(series)
        if sampled:
            positions = np.array([int(value) for value in schedule.read_text().split()])[:len(series)]
            grid = max(int(acqu2s.get("NusTD", 0)) // (2 if mode == ECHO_ANTIECHO else 1), int(positions.max()) + 1)
            series = reconstruct(series[:len(positions)], positions, grid)
        rows = max(grid, min(int(proc2s["SI"]), 4 * grid))   # TopSpin's size, but no more than fourfold zero-filling
        series = series * _window(grid, proc2s)[:, None]
        series[0] *= .5
        both = np.fft.fftshift(np.fft.fft(series, n=rows, axis=0), axes=0)
        magnitude = int(proc2s.get("PH_mod", 0)) == 2 or not phased
        if mode == ECHO_ANTIECHO:
            data = np.roll((np.abs(both) if magnitude else both.imag)[::-1], 1, axis=0)   # the echo pathway runs the other way
        else:
            data = np.abs(both) if magnitude else both.real
        if not np.all(np.isfinite(data)) or not np.any(data):
            raise ValueError("the transform gave no finite signal")
        axes = []
        for nucleus, values, points in ((nuclei[0], acqus, columns), (nuclei[1], acqu2s, rows)):
            base = float(values["BF1"])
            # SW (ppm) is what the increments were set from; TopSpin 2 leaves a stale SW_h in acqu2s (seen: 2000 Hz for 20833).
            width = float(values["SW"]) * float(values["SFO1"]) if values.get("SW") else float(values["SW_h"])
            centre = (float(values["SFO1"]) - base) * 1e6   # Hz from the base frequency
            record = _axis_record(nucleus, (centre + width / 2 - np.arange(points) * width / points) / base, base, "")
            record["reference_convention"] = (f"{record['reference_compound']} scale from the spectrometer's base frequency, "
                                              "no reference correction")
            axes.append(record)
    except BridgeError:
        raise
    except READ_ERRORS as error:
        raise BridgeError(f"{label} holds only raw 2D data, and it could not be transformed here ({error}). "
                          f"{PROCESS_FIRST}") from error
    solvent = str(acqus.get("SOLVENT", "")).strip("<>")
    return {"kind": kind, "name": f"{label} {kind}", "source_name": label, "solvent": SOLVENTS.get(solvent, solvent) or None,
            "axes": axes, "data": data.astype(np.float64),
            "acquisition": _acquisition(acqus, pulse_program, experiment),
            "processing": {"source": "Raw Bruker 2D data, transformed in this app", "pulse_program": pulse_program,
                           "signed": not magnitude, "increments_sampled": int(len(positions) if sampled else grid),
                           "increments_reconstructed": int(grid - len(positions)) if sampled else 0,
                           "reconstruction": f"iterative soft thresholding, {ROUNDS} rounds" if sampled else None,
                           "phasing": "PHC0 and PHC1 from procs" if phased else "magnitude"}}
