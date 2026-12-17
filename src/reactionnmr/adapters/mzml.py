"""The strongest ions of an LC-MS run, read from an mzML file.

mzML is the open format that vendor software and ProteoWizard's msconvert export. Only the Python
standard library and NumPy are used: the file is XML with base64-encoded, optionally zlib-compressed
arrays.
"""
from __future__ import annotations

import base64
import zlib
from pathlib import Path
from xml.etree import ElementTree

import numpy as np

from ..ions import carbon_isotope_peak
from ..models import BridgeError

BIN_DA = 0.02          # width of the m/z bins the scans are summed in
MOST_MZ = 4000.0
TYPES = {"MS:1000523": "<f8", "MS:1000521": "<f4", "MS:1000522": "<i8", "MS:1000519": "<i4"}
UNCOMPRESSED, ZLIB, MZ, INTENSITY = "MS:1000576", "MS:1000574", "MS:1000514", "MS:1000515"
MS_LEVEL, POSITIVE, NEGATIVE, START_TIME, SECONDS = "MS:1000511", "MS:1000130", "MS:1000129", "MS:1000016", "UO:0000010"


def _name(element):
    return element.tag.rsplit("}", 1)[-1]


def _parameters(element, groups):
    """accession -> cvParam element for the element's own parameters and those of the groups it refers to."""
    found = {}
    for child in element:
        if _name(child) == "cvParam":
            found[child.get("accession")] = child
        elif _name(child) == "referenceableParamGroupRef":
            found.update(groups.get(child.get("ref"), {}))
    return found


def _array(element, groups):
    """(kind, values) of one binaryDataArray; kind is "mz", "intensity" or None for any other array."""
    parameters = _parameters(element, groups)
    kind = "mz" if MZ in parameters else "intensity" if INTENSITY in parameters else None
    if kind is None:
        return None, None
    dtype = next((TYPES[key] for key in TYPES if key in parameters), None)
    if dtype is None or not (ZLIB in parameters or UNCOMPRESSED in parameters):
        raise BridgeError("This mzML file stores its arrays with a compression this app does not read (for example "
                          "MS-Numpress). Export it again with zlib or no compression.")
    raw = base64.b64decode(next((child.text or "" for child in element if _name(child) == "binary"), ""))
    return kind, np.frombuffer(zlib.decompress(raw) if ZLIB in parameters else raw, dtype=dtype).astype(float)


def read_ions(path: Path, *, most=25, relative_floor=.02) -> dict:
    """The strongest ions of the MS1 scans of an mzML run.

    Every MS1 scan is added into 0.02 Da bins. The tallest bin is taken as an ion, its m/z being the
    intensity-weighted mean of the bins within 0.15 Da; bins within 0.3 Da are then set aside and the
    next tallest is taken, until ``most`` ions are found or the next is below ``relative_floor`` of the
    first. An ion one 13C mass above a stronger one is left out as its isotope peak. Each ion carries
    the retention time of the scan in which it was most intense. Ions of the mobile phase and of column
    bleed are not recognised: an ion here is a mass that was seen, not a compound that was found.
    """
    size = int(MOST_MZ / BIN_DA) + 1
    totals, weighted, best, best_time = {}, {}, {}, {}
    groups, scans, polarity = {}, 0, None
    try:
        for _, element in ElementTree.iterparse(str(path), events=("end",)):
            name = _name(element)
            if name == "referenceableParamGroup":
                groups[element.get("id")] = _parameters(element, {})
            elif name == "spectrum":
                parameters = _parameters(element, groups)
                if MS_LEVEL in parameters and parameters[MS_LEVEL].get("value") == "1":
                    time = next((item for item in element.iter() if _name(item) == "cvParam" and item.get("accession") == START_TIME), None)
                    minutes = (float(time.get("value")) / (60 if time.get("unitAccession") == SECONDS else 1)) if time is not None else None
                    arrays = dict(_array(item, groups) for item in element.iter() if _name(item) == "binaryDataArray")
                    mz, intensity = arrays.get("mz"), arrays.get("intensity")
                    if mz is None or intensity is None or len(mz) != len(intensity):
                        raise BridgeError("An MS1 scan in this mzML file has no matching m/z and intensity arrays.")
                    polarity = "-" if NEGATIVE in parameters else "+" if POSITIVE in parameters else "?"
                    if polarity not in totals:
                        totals[polarity], weighted[polarity] = np.zeros(size), np.zeros(size)
                        best[polarity], best_time[polarity] = np.zeros(size), np.full(size, np.nan)
                    keep = (mz > 0) & (mz < MOST_MZ) & (intensity > 0)
                    index, mz, intensity = np.rint(mz[keep] / BIN_DA).astype(int), mz[keep], intensity[keep]
                    np.add.at(totals[polarity], index, intensity)
                    np.add.at(weighted[polarity], index, intensity * mz)
                    in_scan = np.zeros(size)
                    np.maximum.at(in_scan, index, intensity)
                    higher = in_scan > best[polarity]
                    best[polarity][higher] = in_scan[higher]
                    if minutes is not None:
                        best_time[polarity][higher] = minutes
                    scans += 1
                element.clear()
    except BridgeError:
        raise
    except (ElementTree.ParseError, OSError, ValueError, zlib.error) as error:
        raise BridgeError(f"{Path(path).name} could not be read as an mzML file ({error}).") from error
    if not scans:
        raise BridgeError(f"{Path(path).name} holds no MS1 scans.")
    ions = []
    reach, mean = int(round(.3 / BIN_DA)), int(round(.15 / BIN_DA))
    for sign, total in totals.items():
        left, found = total.copy(), []
        while len(found) < most:
            top = int(left.argmax())
            if left[top] <= 0 or (found and left[top] < relative_floor * found[0]["intensity"]):
                break
            near = slice(max(0, top - mean), top + mean + 1)
            found.append({"mz": float(weighted[sign][near].sum() / total[near].sum()), "intensity": float(total[near].sum()),
                          "retention_time_min": None if np.isnan(best_time[sign][top]) else float(best_time[sign][top]),
                          "polarity": sign})
            left[max(0, top - reach):top + reach + 1] = 0
        for ion in found:   # an M+1 isotope peak repeats its parent ion
            parent = any(carbon_isotope_peak(ion["mz"], ion["intensity"], other["mz"], other["intensity"]) for other in found)
            if not parent:
                ions.append(dict(ion, relative_intensity=ion["intensity"] / found[0]["intensity"]))
    return {"source": Path(path).name, "ms1_scans": scans, "ions": sorted(ions, key=lambda ion: -ion["intensity"]),
            "parameters": {"bin_da": BIN_DA, "most": most, "relative_floor": relative_floor}}
