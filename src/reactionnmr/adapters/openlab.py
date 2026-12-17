"""An Agilent OpenLab CDS 2 result set (a folder ending in .rslt) as detector traces and mass spectra.

A result set holds, for each injection, a ``.dx`` archive (the UV signals, the diode-array spectra and the
description of the MS scan records), the mass spectra beside it in ``<injection>.MSScan.bin`` (one record
per scan: time, polarity, where its peaks are) and ``<injection>.MSPeak.bin`` (the peaks of each scan as
m/z values followed by intensities), the vendor software's integration in ``<injection>.rx`` and the list
of signals in ``<name>.acaml``. The UV part is read with rainbow-api; the rest needs only the standard
library and NumPy. Nothing here needs the vendor software.
"""
from __future__ import annotations

import struct
import warnings
import zipfile
from pathlib import Path
from xml.etree import ElementTree

import numpy as np

from ..models import BridgeError

XS = "{http://www.w3.org/2001/XMLSchema}"
SIMPLE = {"xs:byte": "b", "xs:short": "h", "xs:int": "i", "xs:long": "q", "xs:float": "f", "xs:double": "d"}
POLARITY = {0: "+", 1: "-"}       # IonPolarity; the vendor's own "+TIC" and "-TIC" peak tables confirm it
FULL_SCAN = 1                     # ScanType of a full scan
RECORDS_AT = 0x58                 # where MSScan.bin keeps the offset of its first record
RAINBOW_ARRAY_SCALE = 2 ** -17    # the fixed scale rainbow-api applies to a diode-array spectrum in a .dx
MZ_STEP = .1                      # this format writes m/z to one decimal


def injections(path: Path) -> list[Path]:
    """The ``.dx`` archives of a result set, oldest first; ``path`` is the folder, a folder holding it, or one ``.dx``."""
    path = Path(path)
    if path.is_file():
        return [path] if path.suffix.lower() == ".dx" else []
    if not path.is_dir():
        return []
    found = sorted(path.glob("*.dx"))
    if not found:   # an unpacked archive often nests the result set in a folder of the same name
        found = sorted(item for inner in path.iterdir() if inner.is_dir() and inner.suffix.lower() == ".rslt" for item in inner.glob("*.dx"))
    return found


def is_result_set(path: Path) -> bool:
    path = Path(path)
    return path.suffix.lower() in (".rslt", ".dx") and bool(injections(path))


def sequence(path: Path) -> list[dict]:
    """The injections of a result set as the chemist knows them, oldest first: ``{"path", "name", "vial", "acquired",
    "type"}`` each; ``path`` as ``injections`` takes it.

    A result set written for a sequence holds one injection per vial, often of different reactions. ``path`` is the
    injection's ``.dx``, ``name`` its sample name, ``vial`` where it stood, ``acquired`` when it was injected (as the
    files write it) and ``type`` what the sequence table calls it: "Sample", or another word for a blank or a
    standard. They come from the listing (``.acaml``, one ``InjectionMetaData`` per injection); an injection it does
    not list is named from its own ``.dx``, and one that says nothing by its file.
    """
    found, listed = injections(path), {}
    for folder in {dx.parent for dx in found}:
        for listing in sorted(folder.glob("*.acaml")):
            try:
                root = ElementTree.parse(listing).getroot()
            except (ElementTree.ParseError, OSError):
                continue
            for element in root.iter():
                if _local(element) == "InjectionMetaData" and element.get("RawDataFileName"):
                    listed[folder, element.get("RawDataFileName").replace("\\", "/").rsplit("/", 1)[-1].lower()] = element.attrib
    rows = []
    for dx in found:
        facts = listed.get((dx.parent, dx.name.lower()))
        if facts is None:
            try:
                own = _manifest(dx)[1]
            except (zipfile.BadZipFile, ElementTree.ParseError, OSError):
                own = {}
            facts = {"SampleName": own.get("SampleName"), "InjectionAcqDateTime": own.get("RunDateTime")}
        rows.append({"path": dx, "name": facts.get("SampleName") or dx.stem, "vial": facts.get("VialNumber") or "",
                     "acquired": facts.get("InjectionAcqDateTime") or "", "type": facts.get("SampleType") or "Sample"})
    return sorted(rows, key=lambda row: (row["acquired"], row["path"].name))


def _local(element):
    return element.tag.rsplit("}", 1)[-1]


def _child_text(element, name):
    return next(((child.text or "").strip() for child in element if _local(child) == name), "")


def _record_layout(schema: bytes):
    """(field names, struct format) of one scan record, from the schema the acquisition software wrote for it.

    Elements with a named simple or complex type are read in order; an element with no type (the optional
    padding) holds no bytes in the files seen and is left out, which the caller checks against the file size.
    """
    root = ElementTree.fromstring(schema)
    types = {item.get("name"): [(element.get("name"), element.get("type")) for element in item.findall(f"{XS}sequence/{XS}element")
                                if element.get("type")]
             for item in root.findall(XS + "complexType")}

    def fields(name, prefix=""):
        found = []
        for field, kind in types[name]:
            if kind in SIMPLE:
                found.append((prefix + field, SIMPLE[kind]))
            elif kind.split(":")[-1] in types:
                found += fields(kind.split(":")[-1], prefix + field + ".")
        return found

    if "ScanRecordType" not in types:
        raise BridgeError("The run's description of its MS scan records (MSScan.xsd) has no scan record type.")
    listed = fields("ScanRecordType")
    return [name for name, _ in listed], "<" + "".join(code for _, code in listed)


def read_scans(dx: Path) -> list[dict]:
    """Every MS scan of one injection: ``time_min``, ``polarity`` ("+", "-" or None), ``level``, ``full_scan``,
    ``method`` (the scan method's number), ``fragmentor``, ``range`` (lowest and highest m/z scanned), ``mz`` and ``intensity``.

    An empty list when the injection has no mass spectra.
    """
    dx = Path(dx)
    index, peaks = dx.with_name(dx.stem + ".MSScan.bin"), dx.with_name(dx.stem + ".MSPeak.bin")
    if not index.is_file():
        return []
    with zipfile.ZipFile(dx) as archive:
        if "MSData/MSScan.xsd" not in archive.namelist():
            raise BridgeError(f"{dx.name} does not describe its MS scan records, so {index.name} cannot be read.")
        names, layout = _record_layout(archive.read("MSData/MSScan.xsd"))
    size, raw = struct.calcsize(layout), index.read_bytes()
    start = struct.unpack_from("<I", raw, RECORDS_AT)[0] if len(raw) >= RECORDS_AT + 4 else len(raw)
    if start > len(raw) or (len(raw) - start) % size:
        raise BridgeError(f"{index.name} does not hold whole scan records of the {size} bytes its description gives; "
                          "the run may have been interrupted or written by a version this app has not seen.")
    if not peaks.is_file():
        raise BridgeError(f"{peaks.name} is missing beside {index.name}; copy the whole result set folder.")
    stored, scans = np.memmap(peaks, dtype=np.uint8, mode="r"), []
    for offset in range(start, len(raw), size):
        record = dict(zip(names, struct.unpack_from(layout, raw, offset)))
        count, where, length = (record[f"SpectrumParamValues.{key}"] for key in ("PointCount", "SpectrumOffset", "ByteCount"))
        if length != 16 * count or where + length > len(stored):
            raise BridgeError(f"{peaks.name} stores scan {record['ScanID']} in a form this app does not read (it expects "
                              "centroided spectra, as a single-quadrupole LC/MSD writes them).")
        values = np.frombuffer(stored[where:where + length].tobytes(), "<f8")
        scans.append({"time_min": float(record["ScanTime"]), "polarity": POLARITY.get(record.get("IonPolarity")),
                      "level": int(record["MSLevel"]), "full_scan": record["ScanType"] == FULL_SCAN,
                      "method": int(record["ScanMethodID"]), "fragmentor": float(record.get("Fragmentor", 0.)),
                      "range": (float(record.get("MeasuredMassRangeMin", 0.)), float(record.get("MeasuredMassRangeMax", 0.))),
                      "mz": values[:count], "intensity": values[count:]})
    return scans


def _matrix(scans):
    """(m/z axis, time-by-m/z matrix) of centroid scans on a 0.1 Da grid."""
    low = min((scan["range"][0] for scan in scans if scan["range"][1] > scan["range"][0]), default=0.)
    high = max((scan["range"][1] for scan in scans), default=0.)
    seen = np.concatenate([scan["mz"] for scan in scans]) if scans else np.array([])
    if len(seen):
        low, high = min(low or seen.min(), seen.min()), max(high, seen.max())
    low, high = np.floor(low), np.ceil(high)
    axis = np.round(np.arange(low, high + MZ_STEP / 2, MZ_STEP), 4)
    if not scans:
        return axis, np.zeros((0, len(axis)), dtype=np.float32)
    rows = np.repeat(np.arange(len(scans)), [len(scan["mz"]) for scan in scans])
    cells = rows * len(axis) + np.rint((seen - low) / MZ_STEP).astype(int)
    data = np.bincount(cells, weights=np.concatenate([scan["intensity"] for scan in scans]), minlength=len(scans) * len(axis))
    return axis, data.reshape(len(scans), len(axis)).astype(np.float32)


def _manifest(dx):
    """trace id -> the entry of ``injection.acmd`` for it, and the injection's own facts."""
    with zipfile.ZipFile(dx) as archive:
        names = archive.namelist()
        root = ElementTree.fromstring(archive.read("injection.acmd")) if "injection.acmd" in names else None
        device = ElementTree.fromstring(archive.read("MSData/Devices.xml")) if "MSData/Devices.xml" in names else None
    signals, facts = {}, {}
    for element in (root.iter() if root is not None else ()):
        if _local(element) == "Signal":
            signals[_child_text(element, "TraceId").lower()] = {child_name: _child_text(element, child_name)
                                                                 for child_name in ("Description", "Units", "ScaleFactor", "Encoding")}
        elif _local(element) == "InjectionInfo":
            facts = {_local(child): (child.text or "").strip() for child in element if (child.text or "").strip()}
    model = next(((item.text or "").strip() for item in (device.iter() if device is not None else ()) if _local(item) == "ModelNumber"), "")
    return signals, facts, model


def _vendor(folder: Path, dx: Path):
    """What the vendor software recorded about the run's processing: the MS delay it applied and its peak table.

    Returns ``(delay_min or None, {signal name: [peak dicts]}, software)``. A peak has ``retention_time_min``,
    ``area``, ``area_percent``, ``height``, ``start_min``, ``end_min``, ``baseline_code``, ``type``,
    ``baseline_at_peak`` (its baseline under the apex) and, on a peak the software took a spectrum for, ``base_peak_mz``.
    """
    names, delay, software = {}, None, ""
    for listing in sorted(folder.glob("*.acaml")):
        for element in ElementTree.parse(listing).getroot().iter():
            if _local(element) != "Signal" or not element.get("id"):
                continue
            names[element.get("id")] = _child_text(element, "Name")
            shift = next((child for child in element if _local(child) == "TimeShift"), None)
            if _child_text(element, "Type") == "Spectra" and shift is not None and float(shift.get("val", 0)):
                delay = -float(shift.get("val")) * (1 / 60 if shift.get("unit", "min").lower().startswith("s") else 1)
    peaks, results = {}, dx.with_suffix(".rx")
    if results.is_file() and zipfile.is_zipfile(results):
        with zipfile.ZipFile(results) as archive:
            root = ElementTree.fromstring(archive.read("Base/InjectionACAML")) if "Base/InjectionACAML" in archive.namelist() else None
        for element in (root.iter() if root is not None else ()):
            if _local(element) == "DataAnalysisSoftware":
                software = (element.text or "").strip()
            if _local(element) != "SignalResult":
                continue
            signal = next((names.get(child.get("id")) for child in element if _local(child) == "Signal_ID"), None)
            for peak in (child for child in element if _local(child) == "Peak"):
                values = {_local(child): child.get("val") for child in peak if child.get("val") is not None}
                peaks.setdefault(signal or "unnamed signal", []).append({
                    "retention_time_min": float(values["RetentionTime"]), "area": float(values.get("Area", "nan")),
                    "area_percent": float(values.get("AreaPercent", "nan")), "height": float(values.get("Height", "nan")),
                    "start_min": float(values.get("BeginTime", "nan")), "end_min": float(values.get("EndTime", "nan")),
                    "baseline_code": _child_text(peak, "BaselineCode"), "type": _child_text(peak, "Type"),
                    "baseline_at_peak": float(values.get("BaselineRetentionHeight", "nan")),
                    **({"base_peak_mz": float(values["BasePeakMass"])} if "BasePeakMass" in values else {})})
        for found in peaks.values():
            found.sort(key=lambda peak: peak["retention_time_min"])
    return delay, peaks, software


def _gradient_end(folder: Path):
    """The time (min) at which the pump's programme steps back to its starting solvent mix, or None.

    Read from the acquisition method kept in the result set (``.amx``, an archive whose pump settings list each
    change of composition). What elutes after it is the column wash and re-equilibration, not the separation.
    """
    import re

    for method in sorted(folder.glob("*.amx")):
        if not zipfile.is_zipfile(method):
            continue
        with zipfile.ZipFile(method) as archive:
            pumps = [name for name in archive.namelist() if "PumpDriver" in name and not name.endswith(".chk")]
            text = archive.read(pumps[0]).decode("utf-8", "replace") if pumps else ""
        steps = []
        for entry in re.findall(r"<TimetableEntry[^>]*ChangeSolventCompositionType[^>]*>(.*?)</TimetableEntry>", text, flags=re.S):
            values = dict(re.findall(r"<(Time|Percent[A-D])>([^<]*)</\1>", entry))
            if "Time" in values:
                steps.append((float(values["Time"]), tuple(float(values.get(f"Percent{letter}", 0) or 0) for letter in "ABCD")))
        steps.sort()
        back = [time for index, (time, mix) in enumerate(steps) if mix == steps[0][1] and any(other != mix for _, other in steps[:index])]
        if back:
            return back[-1]
    return None


def read_run(path: Path) -> dict:
    """The detector signals and mass spectra of one injection of an OpenLab result set.

    ``path`` is the ``.rslt`` folder (holding one injection; ``sequence`` lists those of one that holds several) or
    the injection's ``.dx`` file. Returns the same
    shape as ``chemstation.read_run`` ({"source", "detectors", "metadata"}) with, in addition: on each MS
    detector its ``polarity`` and, on the run, ``delay_min`` (how much later than the UV detector the vendor
    software took the mass spectrometer to be, or None), ``gradient_end_min`` (``_gradient_end``) and ``vendor``
    (its peak table by signal name and its name). Each single-wavelength UV channel is a detector with one label; the diode-array spectra are one
    detector with a label per wavelength, on the scale the result set states for them.
    """
    import rainbow

    path = Path(path)
    found = injections(path)
    if not found:
        raise BridgeError(f"{path.name} holds no injection (.dx file). Choose the folder ending in .rslt that the instrument wrote.")
    if len(found) > 1:   # a sequence: the window asks which injections to add; here one must be named
        named = ", ".join(f"{row['name']} in {row['path'].name}" for row in sequence(path)[:4])
        raise BridgeError(f"{path.name} holds {len(found)} injections ({named}" + ("…" if len(found) > 4 else "")
                          + "). Add the .dx file of the one you want.")
    dx = found[0]
    try:
        signals, facts, model = _manifest(dx)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            archive = rainbow.read(str(dx))
        scans = read_scans(dx)
        delay, vendor_peaks, software = _vendor(dx.parent, dx)
    except BridgeError:
        raise
    except Exception as error:   # rainbow raises plain Exceptions; a damaged archive raises zipfile and XML errors
        raise BridgeError(f"{path.name} could not be read as an OpenLab result set ({error}).") from error
    described = {entry["Description"]: entry for entry in signals.values()}
    detectors = []
    for item in (archive.datafiles if archive is not None else ()):
        data = np.asarray(item.data, dtype=float)
        if item.detector != "UV" or data.ndim != 2 or not len(item.xlabels):
            continue
        description = item.metadata.get("description", item.name)
        if data.shape[1] > 1:   # the diode-array spectra: rainbow applies a fixed scale, the result set states its own
            stated = float(described.get(description, {}).get("ScaleFactor") or 0)
            data = data * (stated / RAINBOW_ARRAY_SCALE if stated else 1.)
        detectors.append({"name": item.name.rsplit(".", 1)[0], "kind": "UV", "time_min": np.asarray(item.xlabels, dtype=float),
                          "labels": np.asarray(item.ylabels, dtype=float), "data": data, "unit": item.metadata.get("unit"),
                          "mode": None, "description": description,
                          **{key: item.metadata[key] for key in ("wavelength", "bandwidth") if key in item.metadata}})
    other = sum(1 for scan in scans if scan["level"] != 1 or not scan["full_scan"])
    full = [scan for scan in scans if scan["level"] == 1 and scan["full_scan"]]
    methods = {method: {scan["polarity"] for scan in full if scan["method"] == method} for method in sorted({scan["method"] for scan in full})}
    for method, signs in methods.items():
        mine = [scan for scan in full if scan["method"] == method]
        polarity = next(iter(signs)) if len(signs) == 1 else None
        alone = polarity and sum(1 for other in methods.values() if other == signs) == 1
        axis, data = _matrix(mine)
        detectors.append({"name": f"MS {polarity}" if alone else f"MS {polarity or ''} scan {method}".replace("  ", " "), "kind": "MS",
                          "time_min": np.array([scan["time_min"] for scan in mine]), "labels": axis, "data": data, "unit": "counts",
                          "mode": "scan", "polarity": polarity, "fragmentor": mine[0]["fragmentor"], "range": mine[0]["range"]})
    if not detectors:
        raise BridgeError(f"{path.name} holds no UV signal and no mass spectra this app reads.")
    source = dx.parent.name if dx.parent.suffix.lower() == ".rslt" else dx.name
    if len(injections(dx.parent)) > 1:   # one injection of a sequence: its sample tells it from the others
        source = f"{facts.get('SampleName') or dx.stem} ({source})"
    return {"source": source, "detectors": detectors,
            "metadata": {"sample": facts.get("SampleName"), "date": facts.get("RunDateTime"),
                         "method": (facts.get("AcquisitionMethod") or "").replace("\\", "/").rsplit("/", 1)[-1] or None,
                         "injection_volume": " ".join(filter(None, (facts.get("InjectionVolume"), facts.get("InjectionVolumeUnits")))) or None,
                         "mass_spectrometer": model or None, "scans_not_used": other},
            "delay_min": delay, "gradient_end_min": _gradient_end(dx.parent), "vendor": {"peaks": vendor_peaks, "software": software}}
