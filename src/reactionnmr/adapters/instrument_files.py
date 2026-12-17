"""Spectra from Bruker, Varian/Agilent, JEOL and Spinsolve data and JCAMP-DX files, in an archive or not, read with nmrglue.

Mnova documents go to ``mnova_files``. A processed spectrum is taken as the instrument software left
it. A raw 1D FID from a Bruker, Varian or JEOL instrument is Fourier-transformed and phased here
(``_transform``); raw 2D Bruker data goes to ``bruker_2d``, raw 2D JEOL data and 2D JCAMP-DX to ``jeol_jcamp_2d``.
"""
from __future__ import annotations

import re
import warnings
from pathlib import Path

import numpy as np

from ..models import EXPERIMENT_AXES, BridgeError
from . import archives

BRUKER_FILES = {"1r", "2rr", "fid", "ser", "acqus", "procs"}
JCAMP_SUFFIXES = {".jdx", ".dx", ".jcamp"}
READABLE = "a Bruker sample folder or its .zip, an Mnova document (.mnova), or a JCAMP-DX file (.jdx)"
VARIAN_NUCLEI = {"H1": "1H", "C13": "13C", "F19": "19F", "P31": "31P"}
JEOL_NUCLEI = {"Proton": "1H", "Carbon13": "13C", "Nitrogen15": "15N", "Fluorine19": "19F", "Phosphorus31": "31P"}
SPINSOLVE_SPECTRA = ("spectrum_processed.1d", "spectrum.1d")   # as processed in Spinsolve, else its plain transform
UNCHECKED = ("{label} was read with the Spinsolve reader, which has not yet read a spectrum file from an instrument: "
             "compare a peak you know with its expected shift before relying on this spectrum.")
SOLVENTS = {"DMSO": "DMSO-d6", "MeOD": "CD3OD", "Acetone": "acetone-d6", "Tol": "toluene-d8", "THF": "THF-d8",
            "Pyr": "pyridine-d5"}   # TopSpin's short names
TWO_D = (("hsqc", "HSQC"), ("hmqc", "HMQC"), ("hmbc", "HMBC"), ("cosy", "COSY"), ("tocsy", "TOCSY"), ("mlev", "TOCSY"),
         ("dipsi", "TOCSY"), ("noesy", "NOESY"), ("roesy", "ROESY"),
         ("hsqc", "15N HSQC"), ("hmqc", "15N HSQC"), ("hmbc", "15N HMBC"))
# A one-bond map with a relay after it (HSQC-TOCSY, HMQC-NOESY): its peaks are not all one-bond pairs, so it is not
# read as the map. The relay's name stands beside the map's, or in TopSpin's short form: "di" right after the map's
# name (DIPSI-2, hsqcdietgpsisp.2) or "ml" later in it (MLEV-17, hsqcetgpml).
RELAYED = re.compile(r"h[sm]qc.*(?:tocsy|toxy|mlev|dipsi|noesy|roesy|cosy)|(?:tocsy|toxy|mlev|dipsi|noesy|roesy|cosy).*h[sm]qc"
                     r"|h[sm]qcdi|h[sm]qc\w*ml")
READ_ERRORS = (OSError, ValueError, KeyError, IndexError, TypeError)
# Exponential window applied to a raw FID. 31P: 1 Hz, about the width of a 1H-decoupled 31P line at 162 to 243 MHz,
# which roughly maximises its signal to noise and still resolves P-P and P-C couplings of 3 Hz and more.
LINE_BROADENING_HZ = {"1H": 0.3, "13C": 1.0, "19F": 0.3, "31P": 1.0}


def is_instrument_path(path: Path) -> bool:
    return (path.is_dir() or path.name in BRUKER_FILES or path.suffix.lower() in JCAMP_SUFFIXES | {".mnova", ".jdf"}
            or bool(archives.ending(path)))


def is_lcms_path(path: Path) -> bool:
    """A chromatography or mass-spectrometry run, read by ``AnalysisController.import_lcms``: Agilent OpenLab
    ``.rslt``/``.dx``, ChemStation ``.D`` (a MassHunter ``.D`` is recognized and asks for an .mzML export), Waters ``.raw``, ``.mzML``, ``.mzXML``, ANDI ``.cdf``/``.nc``,
    JCAMP-DX mass spectra, NIST ``.msp``, Mascot ``.mgf`` or headered chromatogram/MS text exports."""
    from .chromatography import is_chromatography_path
    return is_chromatography_path(path)


def unsupported_reason(path: Path) -> str:
    """One sentence for a file this app does not read: what it is and what to add instead."""
    return f"{path.name} is not a file this app reads. Add {READABLE}."


def experiment_kind(nuclei: list[str], pulse_program: str) -> str | None:
    """The app's experiment type for these axis nuclei and this pulse-program name, or None when unsupported."""
    text = pulse_program.lower()
    if len(nuclei) == 1:
        if nuclei[0] == "13C" and "dept" in text:
            return "DEPT"
        if nuclei[0] == "13C" and ("apt" in text or "jmod" in text):
            return "APT"
        return nuclei[0] if nuclei[0] in ("1H", "13C", "19F", "31P") else None
    if RELAYED.search(text):
        return None
    return next((kind for word, kind in TWO_D if word in text and EXPERIMENT_AXES[kind] == nuclei), None)


def _axis_record(isotope, values, frequency, origin):
    reference = {"19F": "CFCl3", "31P": "H3PO4"}.get(isotope, "TMS")   # 31P: 85 % H3PO4 at 0 ppm
    return {"isotope": isotope, "values": values, "frequency_mhz": float(frequency) if frequency else None,
            "reference_compound": reference, "reference_convention": f"{reference} scale, as referenced in {origin}"}


def _acquisition(acqus: dict, pulse_program: str, experiment: Path | None = None) -> dict:
    """What decides whether integrals are quantitative: relaxation delay (D1), acquisition time, the pulse program,
    the lengths of its excitation pulses (P0, P1), where the transmitter sat, and whether 1H was decoupled."""
    def number(value):
        return float(value) if isinstance(value, (int, float)) and np.isfinite(value) else None

    def listed(name, index):
        values = acqus.get(name)
        return number(values[index]) if isinstance(values, (list, tuple)) and len(values) > index else None

    width, points = number(acqus.get("SW_h")), number(acqus.get("TD"))
    offset, base = number(acqus.get("O1")), number(acqus.get("BF1"))
    pulprog = str(acqus.get("PULPROG", "")).strip("<>")
    text = (pulse_program or pulprog).lower()
    mixing = None
    if "roesy" in text:
        p15 = listed("P", 15)
        mixing = p15 / 1e6 if p15 and p15 > 0 else (listed("D", 8) if (listed("D", 8) or 0) > 0 else None)
    elif "noesy" in text:
        d8 = listed("D", 8)
        mixing = d8 if d8 and d8 > 0 else None
    elif any(word in text for word in ("tocsy", "mlev", "dipsi")):
        d9 = listed("D", 9)
        mixing = d9 if d9 and d9 > 0 else None
    return {"acquired_at": acquired_at(acqus.get("DATE")),
            "relaxation_delay_s": listed("D", 1), "acquisition_time_s": points / (2 * width) if width and points else None,
            "pulse_program": pulprog, "scans": number(acqus.get("NS")),
            "pulse_p0_us": listed("P", 0), "pulse_p1_us": listed("P", 1),
            "carrier_ppm": offset / base if offset is not None and base else None,
            "proton_decoupled": _decoupled(experiment) if experiment else None,
            **({"mixing_time_s": round(mixing, 6)} if mixing is not None else {})}


def acquired_at(date) -> str | None:
    """When a spectrum was acquired, from its parameters' DATE (seconds since 1970, UTC) as ISO 8601; None without one.
    Later timepoints of one tube are told apart by it (a tube kept 71 h after its 30 min spectrum is a mixture of its own)."""
    try:
        seconds = float(date)
    except (TypeError, ValueError):
        return None
    if not np.isfinite(seconds) or seconds <= 0:
        return None
    from datetime import datetime, timezone
    return datetime.fromtimestamp(seconds, tz=timezone.utc).isoformat(timespec="seconds")


def _decoupled(experiment: Path) -> bool | None:
    """Whether the pulse program stored with a Bruker experiment switches on composite-pulse decoupling; None when it is not stored."""
    for name in ("pulseprogram", "pulseprogram.precomp"):
        try:
            lines = (experiment / name).read_text(encoding="utf-8", errors="replace").splitlines()
        except OSError:
            continue
        return any("cpd" in line.split(";")[0].lower() for line in lines if not line.lstrip().startswith("#"))
    return None


def bruker_folders(path: Path) -> list[Path]:
    """The processed-data folder (pdata/N) of every experiment at or under a picked file or folder."""
    folder = path if path.is_dir() else path.parent
    if (folder / "procs").exists():
        return [folder]

    def number(item):
        return str(item.parent), len(item.name), item.name   # 2 before 10

    experiments = [folder] if (folder / "acqus").exists() else sorted(
        (item.parent for pattern in ("*/acqus", "*/*/acqus") for item in folder.glob(pattern)), key=number)
    found = []
    for experiment in experiments:
        processed = [item.parent for item in experiment.glob("pdata/*/procs")
                     if (item.parent / "1r").exists() or (item.parent / "2rr").exists()]
        found.append(min(processed, key=number) if processed else experiment / "pdata" / "1")
    return found


def read_bruker(pdata: Path) -> dict:
    """One processed TopSpin spectrum as a payload for ``AnalysisController.add_experiment``."""
    import nmrglue

    experiment = pdata.parent.parent
    label = f"{experiment.parent.name}/{experiment.name}"
    if not ((pdata / "1r").exists() or (pdata / "2rr").exists()):
        if (experiment / "ser").exists():
            from .bruker_2d import read_bruker_2d   # imported here: that module takes its helpers from this one
            return read_bruker_2d(experiment, pdata)
        return read_bruker_fid(experiment)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            imaginary = None
            if (pdata / "1r").exists() and (pdata / "1i").exists():   # kept so that the phase can be adjusted afterwards
                parameters, (data, imaginary) = nmrglue.bruker.read_pdata(str(pdata), all_components=True)
            else:
                parameters, data = nmrglue.bruker.read_pdata(str(pdata))
        acquisition = parameters.get("acqus", {})
        processing = [parameters["procs"], parameters.get("proc2s")][:data.ndim]   # direct dimension (F2) first
        # TopSpin stores, per dimension, the ppm of the first point, the width in Hz and the reference frequency.
        axes = [item["OFFSET"] - np.arange(item["SI"]) * item["SW_p"] / item["SF"] / item["SI"] for item in processing]
        nuclei = [str(item.get("AXNUC") or (acquisition.get("NUC1") if index == 0 else "")).strip("<>")
                  for index, item in enumerate(processing)]
    except READ_ERRORS as error:
        raise BridgeError(f"{label} could not be read as processed TopSpin data ({error}).") from error
    pulse_program = " ".join(str(acquisition.get(key, "")).strip("<>") for key in ("PULPROG", "EXP")).strip()
    kind = experiment_kind(nuclei, pulse_program) if data.ndim <= 2 else None
    if kind is None:
        raise BridgeError(f"{label} was left out: {data.ndim}D {' / '.join(nuclei)} data with pulse program "
                          f"'{pulse_program or 'unknown'}' is not an experiment type this app compares.")
    if data.shape != tuple(len(axis) for axis in reversed(axes)):
        raise BridgeError(f"{label} could not be read: the data has {data.shape} points but its parameters describe "
                          f"{tuple(len(axis) for axis in reversed(axes))}.")
    solvent = str(acquisition.get("SOLVENT", "")).strip("<>")
    return {"kind": kind, "name": f"{label} {kind}", "source_name": label, "solvent": SOLVENTS.get(solvent, solvent) or None,
            "axes": [_axis_record(nucleus, axis, item["SF"], "TopSpin") for nucleus, axis, item in zip(nuclei, axes, processing)],
            "data": data, "acquisition": _acquisition(acquisition, pulse_program, experiment),
            **({"imaginary": imaginary} if imaginary is not None and imaginary.shape == data.shape else {}),
            "processing": {"source": "Bruker TopSpin processed data", "pulse_program": pulse_program,   # PH_mod 2, 3: magnitude, power
                           "signed": not any(int(item.get("PH_mod", 1)) in (2, 3) for item in processing)}}


def _transform(fid, width_hz: float, kind: str, delay: float = 0.):
    """A complex 1D FID as (complex spectrum with the highest frequency first, phase applied, points, points acquired).

    The FID is multiplied by an exponential window, zero-filled to twice the next power of two and
    Fourier-transformed, then phased automatically by entropy minimisation (ACME, Chen et al. 2002, as
    implemented in nmrglue). ``delay``: points of digital-filter delay before time zero, kept in the FID and taken
    off after the transform as the first-order phase they amount to (360 degrees per point across the width).
    Dropping the whole points instead left the first point before time zero, and the spectrum's two ends then
    curled away from the middle: in a 400 MHz JEOL 1H FID by 1.9 per mille of the tallest line at -2.5 ppm, 0.1 kept.
    """
    import nmrglue

    if not np.iscomplexobj(fid):
        raise ValueError("the FID was acquired without quadrature detection")
    acquired = len(fid)
    points = 2 ** int(np.ceil(np.log2(acquired))) * 2
    fid = nmrglue.proc_base.em(fid, lb=LINE_BROADENING_HZ[kind] / width_hz)
    if not delay:
        fid[0] *= .5   # the first point of a FID counts half in a discrete Fourier transform
    spectrum = nmrglue.proc_base.fft(nmrglue.proc_base.zf_size(fid, points))
    spectrum = spectrum * np.exp(2j * np.pi * (np.arange(points) - points // 2) * delay / points)
    spectrum, phase = nmrglue.proc_autophase.autops(spectrum, "acme", return_phases=True, disp=False)
    spectrum = nmrglue.proc_base.rev(spectrum)
    if not np.all(np.isfinite(spectrum)) or not np.any(spectrum):
        raise ValueError("the transform gave no finite signal")
    return spectrum, phase, points, acquired


def _fid_axis(carrier_hz: float, width_hz: float, points: int, base_mhz: float) -> np.ndarray:
    """The ppm of each point of a spectrum from ``_transform``; ``carrier_hz`` is the carrier's offset from 0 ppm.

    After the reversal in ``_transform`` the carrier lies on point ``points / 2 - 1``, so the first point is one
    point short of the high-frequency edge. TopSpin's own grid agrees: comparing 2D transforms with its spectra
    point by point is what showed the single-point difference.
    """
    return (carrier_hz + width_hz / 2 - (np.arange(points) + 1) * width_hz / points) / base_mhz


def _fid_processing(source: str, pulse_program: str, kind: str, acquired: int, points: int, phase) -> dict:
    return {"source": source, "pulse_program": pulse_program, "signed": True,
            "line_broadening_hz": LINE_BROADENING_HZ[kind], "acquired_points": int(acquired),
            "transform_points": int(points), "phasing": "ACME entropy minimisation (nmrglue)",
            "automatic_phase_degrees": [float(value) for value in phase]}


def varian_folders(path: Path) -> list[Path]:
    """Every Varian/Agilent experiment folder (it holds ``fid`` and ``procpar``) at or under a picked file or folder."""
    folder = path if path.is_dir() else path.parent
    if (folder / "procpar").exists():
        return [folder]
    return sorted(item.parent for pattern in ("*/procpar", "*/*/procpar") for item in folder.glob(pattern))


def read_varian(folder: Path) -> dict:
    """A raw 1D Varian/Agilent FID, transformed here, as a payload for ``AnalysisController.add_experiment``.

    The FID is conjugated first: Varian's quadrature convention is the mirror image of Bruker's (nmrglue's
    converter negates the imaginary part for the same reason). The ppm scale comes from ``rfl`` and ``rfp``,
    the position VnmrJ gave the reference line, with ``reffrq`` (else ``sfrq``) as the frequency of 1 ppm.
    Checked on one instrument file (VnmrJ 4.1, 500 MHz 1H of 2-ethyl-1-indanone in CDCl3): the spectrum is
    not mirrored and its signals lie within 0.015 ppm of literature shifts.
    """
    import nmrglue

    label = folder.name[:-4] if folder.name.lower().endswith(".fid") else folder.name
    export = "Export the processed spectrum from VnmrJ or Mnova as JCAMP-DX (.jdx) and add that file."
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            parameters, fid = nmrglue.varian.read(str(folder))
        procpar = parameters["procpar"]

        def value(name, default=""):
            return procpar[name]["values"][0] if name in procpar and procpar[name]["values"] else default

        nucleus = VARIAN_NUCLEI.get(str(value("tn")), str(value("tn")))
        pulse_program = str(value("seqfil"))
        fid = np.squeeze(fid)
        if fid.ndim != 1:
            raise BridgeError(f"{label} was left out: it holds 2D or arrayed Varian/Agilent data, which is not "
                              f"transformed here. {export}")
        kind = experiment_kind([nucleus], pulse_program)
        if kind not in LINE_BROADENING_HZ:
            raise BridgeError(f"{label} was left out: a raw {nucleus or 'unlabelled-nucleus'} FID with pulse sequence "
                              f"'{pulse_program or 'unknown'}' is not transformed here. {export}")
        width, frequency = float(value("sw")), float(value("reffrq") or value("sfrq"))
        right_edge_hz = float(value("rfp")) - float(value("rfl"))
        spectrum, phase, points, acquired = _transform(np.conj(fid), width, kind)
        axis = _fid_axis(right_edge_hz + width / 2, width, points, frequency)
    except BridgeError:
        raise
    except READ_ERRORS as error:
        raise BridgeError(f"{label} could not be read as Varian/Agilent data ({error}). {export}") from error
    solvent = str(value("solvent"))
    record = _axis_record(nucleus, axis, frequency, "VnmrJ")
    return {"kind": kind, "name": f"{label} {kind}", "source_name": label, "solvent": SOLVENTS.get(solvent, solvent) or None,
            "axes": [record], "data": spectrum.real, "imaginary": spectrum.imag,
            "processing": _fid_processing("Raw Varian/Agilent FID, transformed in this app", pulse_program, kind, acquired, points, phase)}


def _jeol_group_delay(orders: str, factors: str) -> float:
    """Points of delay the JEOL digital filter puts before the FID.

    ``orders`` starts with the number of filter stages, followed by each stage's order in equally many digits;
    ``factors`` has one decimation digit per stage. Each stage delays by half its order less one, counted in
    points of the rate before the later stages decimate (the rule used by the cheminfo JEOL converter).
    """
    stages = int(orders[0])
    width = len(orders[1:]) // stages
    order = [int(orders[1 + index * width:1 + (index + 1) * width]) for index in range(stages)]
    factor = [int(digit) for digit in factors[:stages]]
    return sum((order[index] - 1) / float(np.prod(factor[index:])) for index in range(stages)) / 2


def read_jeol(path: Path) -> dict:
    """A raw JEOL Delta experiment (``.jdf``), transformed here, as a payload for ``AnalysisController.add_experiment``.

    2D data go to ``jeol_jcamp_2d``. For a 1D FID the points the digital filter puts before the FID are kept and their
    delay is taken off as a first-order phase (``_transform``). The ppm scale
    comes from ``x_offset``, the shift Delta gave the carrier. Checked on a 400 MHz 1H and 13C FID of rutin against
    Mnova's spectra of the same FIDs: the signals fall on the same shifts, and the mirrored alternative does not
    correlate at all.
    """
    import nmrglue

    label = path.stem
    export = "Export the processed spectrum from Delta or Mnova as JCAMP-DX (.jdx) and add that file."
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            contents, fid = nmrglue.jeol.read(str(path))
        header, values = contents["header"], contents["parameters"]
        dimensions = int(header["data_dimension_number"])
        raw = all(unit[2] == "second" for unit in header["units"][:dimensions]) and np.iscomplexobj(fid)
        if dimensions == 2 and raw:
            from .jeol_jcamp_2d import read_jeol_2d   # imported here: that module takes its helpers from this one
            return read_jeol_2d(path, contents, fid)
        if dimensions != 1 or not raw:
            raise BridgeError(f"{label} was left out: it holds {dimensions}D data already processed in Delta, and only raw "
                              f"data (the .jdf as acquired) are read from a JEOL file. {export}"
                              if dimensions <= 2 else f"{label} was left out: it holds {dimensions}D data. {export}")
        domain = str(values.get("x_domain", ""))
        nucleus, pulse_program = JEOL_NUCLEI.get(domain, domain), str(values.get("experiment", ""))
        kind = experiment_kind([nucleus], pulse_program)
        if kind not in LINE_BROADENING_HZ:
            raise BridgeError(f"{label} was left out: a raw {nucleus or 'unlabelled-nucleus'} FID from experiment "
                              f"'{pulse_program or 'unknown'}' is not transformed here. {export}")
        frequency, width = float(values["x_freq"]) / 1e6, float(values["x_sweep"])
        delay = (_jeol_group_delay(str(values["orders"]), str(values["factors"]))
                 if str(values.get("digital_filter", "")).upper() == "TRUE" else 0.)
        spectrum, phase, points, acquired = _transform(np.asarray(fid), width, kind, delay)
        axis = _fid_axis(float(values["x_offset"]) * frequency, width, points, frequency)
    except BridgeError:
        raise
    except READ_ERRORS as error:
        raise BridgeError(f"{label} could not be read as a JEOL file ({error}). {export}") from error
    solvent = str(values.get("solvent", ""))
    return {"kind": kind, "name": f"{label} {kind}", "source_name": path.name, "solvent": SOLVENTS.get(solvent, solvent) or None,
            "axes": [_axis_record(nucleus, axis, frequency, "JEOL Delta")], "data": spectrum.real, "imaginary": spectrum.imag,
            "processing": _fid_processing("Raw JEOL FID, transformed in this app", pulse_program, kind, acquired, points, phase)}


def spinsolve_folders(path: Path) -> list[Path]:
    """Every Magritek Spinsolve experiment folder (it holds ``acqu.par``) at or under a picked file or folder."""
    folder = path if path.is_dir() else path.parent
    if (folder / "acqu.par").exists():
        return [folder]
    return sorted(item.parent for pattern in ("*/acqu.par", "*/*/acqu.par") for item in folder.glob(pattern))


def read_spinsolve(folder: Path) -> dict:
    """The spectrum Spinsolve saved in an experiment folder as a payload for ``AnalysisController.add_experiment``.

    ``spectrum_processed.1d`` (as processed in Spinsolve) is preferred to ``spectrum.1d`` (its plain
    transform); both carry their own ppm axis. A folder with only the FID, which is all the Spinsolve
    Expert software writes, is not transformed here. The parameter names were checked against one real
    Expert folder; no spectrum file from an instrument has been read, only files made to nmrglue's description.
    """
    import nmrglue

    label = folder.name
    name = next((item for item in SPINSOLVE_SPECTRA if (folder / item).exists()), None)
    if name is None:
        raise BridgeError(f"{label} was left out: it holds a Spinsolve FID but no transformed spectrum (spectrum.1d). "
                          "Export the spectrum from Spinsolve or Mnova as JCAMP-DX (.jdx) and add that file.")
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            parameters, data = nmrglue.spinsolve.read(str(folder), specfile=name)
        acquisition = parameters["acqu"]
        axis = np.asarray(parameters["spectrum"]["xaxis"], dtype=float)
        nucleus = str(acquisition.get("rxChannel") or acquisition.get("nucleus") or "")
        pulse_program = str(acquisition.get("Protocol") or acquisition.get("experiment") or "")
        kind = experiment_kind([nucleus], pulse_program)
        if kind is None:
            raise BridgeError(f"{label} is a {nucleus or 'unlabelled-nucleus'} spectrum; this app reads 1H, 13C, 19F and 31P.")
        if len(axis) != len(data) or len(axis) < 2 or not np.all(np.isfinite(axis)) or abs(axis[0]) > 1000:
            raise ValueError("its axis is not a ppm scale of the same length as the spectrum")
        frequency = float(acquisition["b1Freq"])
    except BridgeError:
        raise
    except READ_ERRORS as error:
        raise BridgeError(f"{label} could not be read as a Spinsolve spectrum ({error}). Export the spectrum from "
                          "Spinsolve or Mnova as JCAMP-DX (.jdx) and add that file.") from error
    solvent = str(acquisition.get("Solvent", ""))
    return {"kind": kind, "name": f"{label} {kind}", "source_name": label, "solvent": SOLVENTS.get(solvent, solvent) or None,
            "axes": [_axis_record(nucleus, axis, frequency, "Spinsolve")], "data": np.asarray(data.real, dtype=float),
            "imaginary": np.asarray(data.imag, dtype=float),
            "processing": {"source": f"Magritek Spinsolve {name}", "pulse_program": pulse_program, "signed": True}}


def read_bruker_fid(experiment: Path) -> dict:
    """A raw 1D Bruker FID, transformed here, as a payload for ``AnalysisController.add_experiment``.

    The digital-filter delay is removed, the FID is multiplied by an exponential window, zero-filled
    to twice the next power of two and Fourier-transformed, then phased automatically by entropy
    minimisation (ACME, Chen et al. 2002, as implemented in nmrglue). The ppm scale is measured from
    the spectrometer's base frequency: no reference correction (TopSpin's SR) is known for a raw FID.
    The imaginary part is kept so that the phase can be adjusted afterwards.
    """
    import nmrglue

    label = f"{experiment.parent.name}/{experiment.name}"
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            parameters, fid = nmrglue.bruker.read(str(experiment))
            acquisition = parameters["acqus"]
            nucleus = str(acquisition.get("NUC1", "")).strip("<>")
            pulse_program = " ".join(str(acquisition.get(key, "")).strip("<>") for key in ("PULPROG", "EXP")).strip()
            kind = experiment_kind([nucleus], pulse_program) if fid.ndim == 1 else None
            if kind not in LINE_BROADENING_HZ:   # DEPT and APT signals have both signs, which automatic phasing reads as a phase error
                raise BridgeError(f"{label} was left out: a raw {nucleus or 'unlabelled-nucleus'} FID with pulse program "
                                  f"'{pulse_program or 'unknown'}' is not transformed here. Process it in TopSpin or Mnova first.")
            width, base = float(acquisition["SW_h"]), float(acquisition["BF1"])
            spectrum, phase, points, acquired = _transform(nmrglue.bruker.remove_digital_filter(parameters, fid), width, kind)
        axis = _fid_axis(float(acquisition["O1"]), width, points, base)
    except BridgeError:
        raise
    except READ_ERRORS as error:
        raise BridgeError(f"{label} holds only a raw FID, and it could not be transformed here ({error}). "
                          "Process it in TopSpin or Mnova first.") from error
    solvent = str(acquisition.get("SOLVENT", "")).strip("<>")
    record = _axis_record(nucleus, axis, base, "")
    record["reference_convention"] = (f"{record['reference_compound']} scale from the spectrometer's base frequency, "
                                      "no reference correction")
    return {"kind": kind, "name": f"{label} {kind}", "source_name": label, "solvent": SOLVENTS.get(solvent, solvent) or None,
            "axes": [record], "data": spectrum.real, "imaginary": spectrum.imag,
            "acquisition": _acquisition(acquisition, pulse_program, experiment),
            "processing": _fid_processing("Raw Bruker FID, transformed in this app", pulse_program, kind, acquired, points, phase)}


def read_jcamp(path: Path) -> dict:
    """A processed 1D or 2D spectrum from a JCAMP-DX file as a payload for ``AnalysisController.add_experiment``;
    2D (``NTUPLES`` with two dimensions) goes to ``jeol_jcamp_2d``."""
    import nmrglue

    try:
        if path.read_bytes()[:2] != b"PK":
            from .jeol_jcamp_2d import is_ntuples_2d, read_jcamp_2d   # imported here: that module takes helpers from this one
            text = path.read_text(encoding="latin-1")
            if is_ntuples_2d(text):
                return read_jcamp_2d(path, text)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            header, data = nmrglue.jcampdx.read(str(path))

        def first(key):
            return str(header.get(key, [""])[0]).strip()

        if isinstance(data, list):   # a complex spectrum: [real, imaginary]
            data = data[0]
        if "FID" in first("DATATYPE").upper():
            raise BridgeError(f"{path.name} holds a raw FID. Export the transformed spectrum as JCAMP-DX and add that file.")
        if data is None or np.ndim(data) != 1:
            raise BridgeError(f"{path.name} holds no 1D spectrum or 2D spectrum (NTUPLES) that this app reads.")
        if "SYMBOL" in header:   # NTUPLES layout: one comma-separated entry per variable
            column = [item.strip() for item in first("SYMBOL").split(",")].index("X")
            start, end, units = (first(key).split(",")[column].strip() for key in ("FIRST", "LAST", "UNITS"))
        else:
            start, end, units = first("FIRSTX"), first("LASTX"), first("XUNITS")
        frequency = float(first(".OBSERVEFREQUENCY") or 0)
        if units.upper() != "PPM" and not frequency:
            raise BridgeError(f"{path.name} gives its axis in {units or 'unnamed units'} without an observe frequency, "
                              "so no ppm scale can be made.")
        axis = np.linspace(float(start), float(end), len(data)) / (1 if units.upper() == "PPM" else frequency)
        # TopSpin writes X in Hz from the right-hand edge and says in .SHIFT REFERENCE which point has which shift.
        reference = [item.strip() for item in first(".SHIFTREFERENCE").split(",")]
        if len(reference) == 4 and units.upper() != "PPM":
            point = int(float(reference[2])) - 1
            if 0 <= point < len(axis):
                axis = axis + float(reference[3]) - axis[point]
    except BridgeError:
        raise
    except READ_ERRORS as error:
        if path.read_bytes()[:2] == b"PK":   # a zip container: Agilent OpenLab CDS 2 also names its result files .dx
            raise BridgeError(f"{path.name} is an Agilent OpenLab LC-MS injection, not a JCAMP-DX spectrum. Drop it, or the "
                              ".rslt folder it sits in, on the window to read it as the LC-MS run.") from error
        raise BridgeError(f"{path.name} could not be read as a JCAMP-DX spectrum ({error}).") from error
    nucleus = first(".OBSERVENUCLEUS").replace("^", "")
    pulse_program = " ".join(first(key).strip("<>") for key in ("$PULPROG", "$EXP")).strip()
    kind = experiment_kind([nucleus], pulse_program)
    if kind is None:
        raise BridgeError(f"{path.name} is a {nucleus or 'unlabelled-nucleus'} spectrum; this app reads 1H, 13C, 19F and 31P.")
    solvent = first(".SOLVENTNAME") or first("$SOLVENT").strip("<>")
    return {"kind": kind, "name": path.stem, "source_name": path.name, "solvent": SOLVENTS.get(solvent, solvent) or None,
            "axes": [_axis_record(nucleus, axis, frequency, "the JCAMP-DX file")], "data": np.asarray(data, dtype=float),
            "processing": {"source": "JCAMP-DX processed spectrum", "pulse_program": pulse_program, "signed": True}}


def _read_file(path: Path) -> tuple[list[dict], list[str]]:
    """The spectra of one file: a MestReNova document, a JCAMP-DX or a JEOL file."""
    if path.suffix.lower() == ".mnova":
        from .mnova_files import read_mnova   # imported here: that module takes its helpers from this one
        return read_mnova(path)
    return [read_jeol(path) if path.suffix.lower() == ".jdf" else read_jcamp(path)], []


def read_spectra(path: Path) -> tuple[list[dict], list[str]]:
    """Spectrum payloads from a spectrum file, a sample folder or an archive of either, and the reason for each
    spectrum left out.

    Each payload says in ``source_path`` where it was read from: the folder (for TopSpin the processed-data folder)
    or the file, for a document of several spectra the document, and for an archive (unpacked to a temporary folder
    for the reading only) the archive followed by the place inside it.
    """
    if not path.exists():   # otherwise the folder beside a mistyped path would be read in its place
        raise BridgeError(f"{path.name} was not found.")
    if archives.is_archive(path):
        with archives.unpacked(path) as folder:
            spectra, skipped = read_spectra(folder)
            return [dict(spectrum, source_path=str(archives.origin(spectrum["source_path"]))) for spectrum in spectra], skipped
    if path.is_file() and (path.suffix.lower() in (".mnova", ".jdf") or path.suffix.lower() in JCAMP_SUFFIXES):
        spectra, skipped = _read_file(path)
        return [dict(spectrum, source_path=str(path)) for spectrum in spectra], skipped
    from .mnova_files import read_mnova   # imported here: that module takes its helpers from this one

    sources = [(read_bruker, folder) for folder in bruker_folders(path)]
    sources += [(read_varian, folder) for folder in varian_folders(path)]
    sources += [(read_spinsolve, folder) for folder in spinsolve_folders(path)]
    if path.is_dir():   # spectrum files lying in the folder or up to two folders down, as in an unpacked zip
        files = [item for pattern in ("*", "*/*", "*/*/*") for item in sorted(path.glob(pattern)) if item.is_file()]
        sources += [(read_jcamp, item) for item in files if item.suffix.lower() in JCAMP_SUFFIXES and not is_lcms_path(item)]
        sources += [(read_jeol, item) for item in files if item.suffix.lower() == ".jdf"]
        sources += [(read_mnova, item) for item in files if item.suffix.lower() == ".mnova"]
    spectra, skipped = [], []
    for read, source in sources:
        try:
            found = read(source)
        except BridgeError as error:
            skipped.append(str(error))
            continue
        if read is read_mnova:   # a document holds several spectra and its own reasons for any left out
            spectra += [dict(spectrum, source_path=str(source)) for spectrum in found[0]]
            skipped += found[1]
        else:
            found["source_path"] = str(source)
            spectra.append(found)
            filled = found["processing"].get("increments_reconstructed")
            if filled:   # a raw non-uniformly sampled 2D experiment, transformed in bruker_2d
                sampled = found["processing"]["increments_sampled"]
                skipped.append(f"{found['source_name']} was transformed here from raw data in which {sampled} of "
                               f"{sampled + filled} increments were sampled: peak positions and signs can be relied on, peak "
                               "heights less than in a spectrum processed in TopSpin.")
            if read is read_spinsolve:
                skipped.append(UNCHECKED.format(label=found["source_name"]))
    if not spectra:
        raise BridgeError(" ".join(skipped) or f"No spectrum was found in {path.name}. Add {READABLE}.")
    return spectra, skipped
