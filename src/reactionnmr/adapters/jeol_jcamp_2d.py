"""2D spectra from JCAMP-DX files (``NTUPLES``) and raw 2D JEOL Delta data (``.jdf``), as ``add_experiment`` payloads.

**JCAMP-DX NTUPLES.** A processed 2D spectrum is written as one ``##PAGE=`` per F1 point, each holding the F2 row
(``(F2++(Y..Y))``, AFFN or compressed ASDF). Axes in ppm are taken as given; axes in Hz are measured from 0 ppm and
divided by each nucleus's frequency. Files name only the observed nucleus's frequency (``.OBSERVE FREQUENCY``), so the
other axis's frequency is that one times the ratio of the two nuclei's IUPAC frequency ratios (Ξ; Harris et al.,
Pure Appl. Chem. 2001, 73, 1795). Checked on MestReNova 11 exports of a JEOL 400 MHz edited HSQC and HMBC: the
residual CHD2OD cross-peak falls at 3.31 / 49.1 ppm, and the 13C frequency from Ξ is JEOL's own to 1 part in 10^6.

**Raw JEOL 2D.** Only uniformly sampled data are transformed. F2: the digital filter's whole points of delay are
dropped, squared sine-bell window, zero-filling to twice the next power of two, transform. Then by the header's
axis types:

- ``complex`` in both dimensions (hypercomplex, States: cosine and sine increments alternate, as in ``hsqcad``):
  F2's first-order phase is the fraction of a point of filter delay left over (-360 degrees per point); its
  zero-order phase is the one that maximises the fourth power of the real part over the first increments, a rule
  that does not care about sign, which an edited HSQC needs (entropy phasing, as for 1D, penalises its negative
  CH2 peaks and failed on the test data). The first-order phase is not fitted the same way: a sign-blind rule
  cannot tell a correct phase from one that turns single peaks over, and on made-up data with three peaks it
  turned one. F1 is the real part of the transform of cosine + i sine. The overall sign is then
  chosen so that the strongest cross-peaks are mostly positive (CH and CH3 outnumber CH2 in most mixtures); a
  sample whose strongest cross-peaks are mostly CH2 would get every sign inverted.
- ``real_complex`` (one complex F2 FID per increment, as in a gradient-selected magnitude ``hmbc``): F1 is the
  complex transform of the F2 spectra and the magnitude is kept.

Checked on a JEOL ECZ 400 MHz ``hsqcad_auto`` and ``hmbc`` of one sample against MestReNova's processing of the
same data (its JCAMP-DX export): all 16 of the HMBC's 16 strongest cross-peaks found within 0.04 / 1.5 ppm; 14 of
the edited HSQC's 16 strongest found with Mnova's sign, and all 8 published HSQC pairs of the main compound
(4-O-methyldavidigenin) with the right sign. The raw scale is the spectrometer's: its 13C axis lay 1.3-1.4 ppm below
the published shifts in both experiments (1H within 0.04 ppm), which referencing to the solvent signal removes.
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np

from ..models import BridgeError

XI = {"1H": 100.0, "2H": 15.350609, "13C": 25.145020, "15N": 10.136767, "19F": 94.094011, "31P": 40.480742}
NUCLEUS_NAMES = {"proton": "1H", "carbon13": "13C", "nitrogen15": "15N", "fluorine19": "19F", "phosphorus31": "31P"}
INCREMENTS_CHECKED = 4          # first increments whose F2 spectra set the F2 phase


def nucleus(text: str) -> str:
    """'Carbon13', '^13C', '13C' or 'C13' as the app's '13C'; '' when unknown."""
    word = text.strip().lstrip("^").strip()
    if word.lower() in NUCLEUS_NAMES:
        return NUCLEUS_NAMES[word.lower()]
    match = re.fullmatch(r"(\d+)([A-Za-z]+)|([A-Za-z]+)(\d+)", word)
    if not match:
        return ""
    number, element = (match.group(1), match.group(2)) if match.group(1) else (match.group(4), match.group(3))
    found = f"{number}{element.capitalize()}"
    return found if found in XI else ""


def is_ntuples_2d(text: str) -> bool:
    return bool(re.search(r"^##NTUPLES=", text, re.M)) and bool(re.search(r"^##NUMDIM=\s*2\b", text, re.M))


def read_jcamp_2d(path: Path, text: str) -> dict:
    """A processed 2D spectrum from a JCAMP-DX ``NTUPLES`` block."""
    from nmrglue.fileio.jcampdx import _parse_data

    from .instrument_files import SOLVENTS, _axis_record, experiment_kind

    start = text.index("##NTUPLES=")
    head, block = text[:start], text[start:]

    def field(name, where=block):
        match = re.search(r"^##" + re.escape(name) + r"=\s*(.*?)\s*$", where, re.M)
        return [item.strip() for item in match.group(1).split(",")] if match else []

    symbols, dims = field("SYMBOL"), [int(float(value)) for value in field("VARDIM")]
    if len(symbols) < 3 or len(dims) < 3:
        raise ValueError("its NTUPLES block names no two axes and an intensity")
    units, first, last, factor = field("UNITS"), field("FIRST"), field("LAST"), field("FACTOR")
    names = field(".NUCLEUS") or []
    nuclei = [nucleus(name) for name in names[:2]] if len(names) >= 2 else ["", ""]
    observed = nucleus((field(".OBSERVENUCLEUS", head) or field(".OBSERVE NUCLEUS", head) or [""])[0])
    if not nuclei[1] and observed:   # the direct (second) axis is the observed one
        nuclei[1] = observed
    pulse_program = " ".join(filter(None, [(field(".PULSESEQUENCE", head) or field(".PULSE SEQUENCE", head) or [""])[0],
                                           (field("$PULPROG", head) or [""])[0].strip("<>")]))
    kind = experiment_kind([nuclei[1], nuclei[0]], pulse_program)
    if kind is None:
        raise BridgeError(f"{path.name} holds a 2D spectrum ({' / '.join(item or 'unnamed nucleus' for item in nuclei)}, pulse "
                          f"sequence '{pulse_program or 'unknown'}') of a kind this app does not compare.")
    rows, values = [], []
    for page in re.split(r"^##PAGE=", block, flags=re.M)[1:]:
        values.append(float(page.split("\n", 1)[0].split("=", 1)[-1]))
        table = page[page.index("##DATATABLE="):] if "##DATATABLE=" in page else ""
        lines = table.split("\n")
        body = [line for line in lines[1:] if line.strip() and not line.startswith("##")]
        parsed = _parse_data("\n".join([lines[0].split("=", 1)[-1]] + body)) if body else None
        if parsed is None:
            raise ValueError(f"page {len(values)} could not be decoded")
        row = parsed[0][:dims[1]]
        if len(row) != dims[1]:
            raise ValueError(f"page {len(values)} holds {len(row)} points, not {dims[1]}")
        rows.append(row * float(factor[2]) if len(factor) > 2 and float(factor[2]) else row)
    if len(rows) != dims[0]:
        raise ValueError(f"it holds {len(rows)} pages, not {dims[0]}")
    data = np.array(rows, dtype=float)
    frequency = float((field(".OBSERVEFREQUENCY", head) or field(".OBSERVE FREQUENCY", head) or ["0"])[0] or 0)
    direct = np.linspace(float(first[1]), float(last[1]), dims[1])
    indirect = np.array(values)
    axes = []
    for index, (values_, isotope) in enumerate(((direct, nuclei[1]), (indirect, nuclei[0]))):
        unit = units[1 - index].upper() if len(units) > 1 - index else ""
        own = frequency * XI[isotope] / XI[observed or nuclei[1]] if frequency and isotope in XI else 0
        if unit != "PPM":
            if not own:
                raise BridgeError(f"{path.name} gives its axes in {unit or 'unnamed units'} without the frequencies needed "
                                  "for a ppm scale.")
            values_ = values_ / own
        axes.append(_axis_record(isotope, values_, own or None, "the JCAMP-DX file"))
    for axis, dimension in ((axes[0], 1), (axes[1], 0)):   # highest shift first, as TopSpin's axes run
        if axis["values"][0] < axis["values"][-1]:
            axis["values"] = axis["values"][::-1]
            data = np.flip(data, axis=dimension)
    scheme = (field(".ACQUISITIONSCHEME", head) or [""])[0].upper()
    signed = "NOT PHASE" not in scheme
    solvent = (field(".SOLVENTNAME", head) or field("$SOLVENT", head) or [""])[0].strip("<>")
    return {"kind": kind, "name": f"{path.stem} {kind}", "source_name": path.name, "solvent": SOLVENTS.get(solvent, solvent) or None,
            "axes": axes, "data": data,
            "processing": {"source": "JCAMP-DX processed 2D spectrum", "pulse_program": pulse_program, "signed": signed}}


def _bell(points: int) -> np.ndarray:
    """Squared sine bell shifted by 90 degrees (TopSpin's QSINE with SSB 2)."""
    return np.sin(np.pi / 2 + np.pi / 2 * np.arange(points) / points) ** 2


def _f2(fid: np.ndarray, values: dict, size: int) -> tuple[np.ndarray, float]:
    """F2 spectra of every increment, highest frequency first (as the 1D transform leaves them), and the fraction of a
    point of filter delay that is left in them."""
    from .instrument_files import _jeol_group_delay

    left = 0.0
    if str(values.get("digital_filter", "")).upper() == "TRUE":
        delay = _jeol_group_delay(str(values["orders"]), str(values["factors"]))
        lead, left = int(delay), delay - int(delay)
        fid = np.concatenate([fid[:, lead:], np.zeros((fid.shape[0], lead), fid.dtype)], axis=1)
    fid = fid * _bell(fid.shape[1])
    fid[:, 0] *= .5
    return np.fft.fftshift(np.fft.fft(fid, n=size, axis=1), axes=1)[:, ::-1], left


def _zero_order(rows: np.ndarray, first_order: float) -> float:
    """Zero-order phase (degrees) that makes the real part of ``rows`` most absorptive, whatever the signs, with the
    first-order phase given."""
    import nmrglue

    turned = nmrglue.proc_base.ps(rows, p0=0.0, p1=first_order)
    trial = np.deg2rad(np.arange(0, 180, .5))   # 180 degrees is the same rule with every sign turned
    score = [((turned * np.exp(1j * angle)).real ** 4).sum() for angle in trial]
    return float(np.rad2deg(trial[int(np.argmax(score))]))


def _mostly_positive(data: np.ndarray, count: int = 30) -> np.ndarray:
    """``data`` or its negative, whichever makes the ``count`` tallest local extremes mostly positive (by height)."""
    from scipy.ndimage import maximum_filter

    height = np.abs(data)
    tops = data[(height == maximum_filter(height, size=5)) & (height > 0)]
    tops = tops[np.argsort(np.abs(tops))[::-1][:count]]
    return data if tops.sum() >= 0 else -data


def read_jeol_2d(path: Path, contents: dict, fid: np.ndarray) -> dict:
    """A raw 2D JEOL Delta experiment, transformed here (see the module's description)."""
    import nmrglue

    from .instrument_files import JEOL_NUCLEI, SOLVENTS, _axis_record, _fid_axis, experiment_kind

    header, values = contents["header"], contents["parameters"]
    label = path.stem
    nuclei = [JEOL_NUCLEI.get(str(values.get(f"{axis}_domain", "")), str(values.get(f"{axis}_domain", ""))) for axis in "xy"]
    pulse_program = str(values.get("experiment", ""))
    kind = experiment_kind(nuclei, pulse_program)
    types = [str(item) for item in header["data_axis_type"][:2]]
    export = "Process it in Delta or Mnova and add the spectrum as JCAMP-DX (.jdx)."
    if kind is None:
        raise BridgeError(f"{label} holds raw 2D data ({' / '.join(nuclei)}, experiment '{pulse_program or 'unknown'}') of a "
                          f"kind this app does not compare.")
    if str(values.get("sampling", "Linear")).lower() != "linear":
        raise BridgeError(f"{label} holds non-uniformly sampled raw 2D JEOL data, which is not transformed here. {export}")
    if types not in (["complex", "complex"], ["real_complex", "real_complex"]):
        raise BridgeError(f"{label} holds raw 2D data acquired as {' / '.join(types)}, which is not transformed here. {export}")
    fid = np.asarray(fid)
    columns = 2 ** int(np.ceil(np.log2(fid.shape[1]))) * 2
    spectra, left = _f2(fid, values, columns)
    phased = types[0] == "complex"
    if phased:   # cosine and sine increments alternate
        cosine, sine = spectra[0::2], spectra[1::2]
        p1 = -360.0 * left
        p0 = _zero_order(np.concatenate([cosine[:INCREMENTS_CHECKED], sine[:INCREMENTS_CHECKED]]), p1)
        series = (nmrglue.proc_base.ps(cosine, p0=p0, p1=p1).real + 1j * nmrglue.proc_base.ps(sine, p0=p0, p1=p1).real)
    else:
        series = spectra
    increments = len(series)
    rows = max(increments, min(1024, 4 * increments))
    series = series * _bell(increments)[:, None]
    series[0] *= .5
    both = np.fft.fftshift(np.fft.fft(series, n=rows, axis=0), axes=0)
    data = _mostly_positive(both.real[::-1]) if phased else np.abs(both)
    if not np.all(np.isfinite(data)) or not np.any(data):
        raise ValueError("the transform gave no finite signal")
    axes = []
    for axis, isotope, points in (("x", nuclei[0], columns), ("y", nuclei[1], rows)):
        frequency, width = float(values[f"{axis}_freq"]) / 1e6, float(values[f"{axis}_sweep"])
        axes.append(_axis_record(isotope, _fid_axis(float(values[f"{axis}_offset"]) * frequency, width, points, frequency),
                                 frequency, "JEOL Delta"))
    solvent = str(values.get("solvent", ""))
    return {"kind": kind, "name": f"{label} {kind}", "source_name": path.name, "solvent": SOLVENTS.get(solvent, solvent) or None,
            "axes": axes, "data": data.astype(np.float64),
            "processing": {"source": "Raw JEOL 2D data, transformed in this app", "pulse_program": pulse_program,
                           "signed": phased, "phasing": f"F2 {p0:.0f} / {p1:.0f} degrees: first order from the filter delay, zero order by the "
                           "fourth moment of the real part; overall sign: strongest cross-peaks mostly positive" if phased else "magnitude"}}
