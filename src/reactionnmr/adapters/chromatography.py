"""Universal chromatography and mass-spectrometry readers: LC-MS, UPLC-MS, HPLC, GC-MS, GC and direct MS.

Supported formats:
- Agilent OpenLab result sets (.rslt folders and binary .dx zip containers)
- Agilent ChemStation .D folders (LC-MS, HPLC-DAD/UV, GC-FID .ch, GC-MS data.ms)
- Agilent MassHunter .D folders: recognized; their AcqData binaries are not read, and the message asks for an .mzML export
- Waters MassLynx .raw folders (UPLC-MS, UPLC-PDA, HPLC, GC-MS via rainbow-api)
- PSI mzML (.mzML: full time-resolved chromatograms + MS1 matrices, or direct MS ions)
- mzXML (.mzXML: full time-resolved MS1 runs or direct MS ions)
- ANDI-MS and ANDI-Chromatography NetCDF (.cdf, .nc: GC-MS EI, LC-MS, HPLC, GC-FID)
- JCAMP-DX mass spectra, GC-MS and chromatograms (.jdx, .dx, .jcamp; NMR JCAMP stays in instrument_files)
- NIST .msp and Mascot .mgf mass-spectrum peak lists
- Shimadzu LabSolutions ASCII and explicitly headered chromatogram / MS .csv, .tsv, .txt exports
"""
from __future__ import annotations

import base64
import os
import re
import warnings
import zlib
from pathlib import Path
from xml.etree import ElementTree

import numpy as np

from ..ions import carbon_isotope_peak
from ..models import BridgeError

MIN_RUN_POINTS = 16
MAX_MZ = 4000.0
_NUMBER = r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?"   # a number as instruments write it: "77", "156.01", "1.25e+06"

# Suffixes unconditionally routed to chromatography/MS (excluding .dx/.jdx/.jcamp/.csv/.tsv/.txt which are sniffed)
CHROMATOGRAPHY_FILE_SUFFIXES = {".mzml", ".mzxml", ".cdf", ".nc", ".msp", ".mgf"}
CHROMATOGRAPHY_DIR_SUFFIXES = {".rslt", ".d", ".raw"}
TEXT_SNIFF_SUFFIXES = {".csv", ".tsv", ".txt", ".xy"}
JCAMP_SUFFIXES = {".jdx", ".dx", ".jcamp"}

_SHIMADZU_MARKERS = ("[ms chromatogram]", "[lc chromatogram", "[pda", "[ms spectrum]", "[chromatogram]", "[fid")
_MZ_COL = re.compile(r"^(?:m/z|mz|mass/charge|mass_to_charge|mass)$", re.I)
_TIME_COL = re.compile(r"^(?:r\.?t\.?|retention[\s_]*time|time)(?:\s*\((?:min|minutes|s|sec|seconds)\))?$", re.I)
_INT_COL = re.compile(r"^(?:intensity|abundance|counts?|tic|bpc|mau|au|absorbance|uv|fid|pa|signal|response|area|rel\.?\s*int.*)(?:\s*\([^)]*\))?$", re.I)
_JCAMP_MS_TYPE = re.compile(r"##DATA\s*TYPE\s*=\s*(.+)", re.I)
_ISO_DURATION = re.compile(r"PT(?:(\d+(?:\.\d+)?)H)?(?:(\d+(?:\.\d+)?)M)?(?:(\d+(?:\.\d+)?)S)?", re.I)


def _safe_head_text(path: Path, limit: int = 4096) -> str:
    try:
        with open(path, "rb") as handle:
            raw = handle.read(limit)
    except OSError:
        return ""
    if raw[:2] == b"PK" or b"\x00" in raw[:256]:
        return ""
    return raw.decode("utf-8", errors="ignore")


def _is_jcamp_ms_or_chrom(path: Path) -> bool:
    head = _safe_head_text(path, 4096)
    if not head:
        return False
    match = _JCAMP_MS_TYPE.search(head)
    if not match:
        return False
    kind = match.group(1).strip().upper()
    if "NMR" in kind:
        return False
    return any(word in kind for word in ("MASS", "GC/MS", "GC-MS", "LC/MS", "LC-MS", "CHROMATOGRAM", "GAS CHROM"))


def _is_headered_chrom_or_ms_text(path: Path) -> bool:
    head = _safe_head_text(path, 4096)
    if not head:
        return False
    low = head.lower()
    if any(marker in low for marker in _SHIMADZU_MARKERS):
        return True
    lines = [line.strip() for line in head.splitlines() if line.strip() and not line.lstrip().startswith("#")][:15]
    for line in lines:
        parts = [p.strip().strip('"').strip("'") for p in re.split(r"[\t,;]+", line) if p.strip()]
        if len(parts) < 2:
            continue
        has_mz = any(_MZ_COL.match(p) for p in parts)
        has_time = any(_TIME_COL.match(p) for p in parts)
        has_int = any(_INT_COL.match(p) for p in parts)
        if (has_mz or has_time) and has_int:
            return True
    return False


def _is_waters_raw(path: Path) -> bool:
    if not path.is_dir() or path.suffix.lower() != ".raw":
        return False
    names = {p.name.upper() for p in path.iterdir() if p.is_file()}
    return "_HEADER.TXT" in names or any(name.startswith("_FUNC") and name.endswith(".DAT") for name in names) or any(
        name.startswith("_CHRO") and name.endswith(".DAT") for name in names
    )


def is_chromatography_path(path: Path) -> bool:
    """Whether ``path`` is any chromatography or mass-spectrometry file or folder."""
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix == ".dx" and path.is_file():
        try:
            with open(path, "rb") as handle:
                if handle.read(2) == b"PK":
                    return True
        except OSError:
            return False
        return _is_jcamp_ms_or_chrom(path)
    if suffix == ".rslt":
        from .openlab import is_result_set
        return is_result_set(path)
    if path.is_dir():
        if suffix == ".d":
            return True
        if suffix == ".raw":
            return _is_waters_raw(path)
        return False
    if suffix in CHROMATOGRAPHY_FILE_SUFFIXES:
        return True
    if suffix in JCAMP_SUFFIXES:
        return _is_jcamp_ms_or_chrom(path)
    if suffix in TEXT_SNIFF_SUFFIXES and path.is_file():
        return _is_headered_chrom_or_ms_text(path)
    return False


def runs(path: Path) -> list[dict]:
    """The runs one run folder or file holds, as the chemist names them: ``{"path", "name", "vial", "acquired",
    "type"}`` each. An OpenLab result set written for a sequence gives one per injection (``openlab.sequence``); any
    other folder or file is one run, named by its file and taken for a sample."""
    from . import openlab

    path = Path(path)
    if openlab.is_result_set(path):
        return openlab.sequence(path)
    return [{"path": path, "name": path.stem, "vial": "", "acquired": "", "type": "Sample"}]


def runs_in(folder: Path) -> list[Path]:
    """Every run folder and run file in ``folder`` and the folders below it (an unpacked archive, a sequence's folder
    of ``.D`` runs); a run folder is not looked into."""
    found = []
    for root, folders, files in os.walk(folder):
        taken = sorted(name for name in folders if is_chromatography_path(Path(root, name)))
        folders[:] = sorted(name for name in folders if name not in taken and Path(name).suffix.lower() not in CHROMATOGRAPHY_DIR_SUFFIXES)
        found += [Path(root, name) for name in taken]
        found += [Path(root, name) for name in sorted(files)
                  if Path(name).suffix.lower() in CHROMATOGRAPHY_FILE_SUFFIXES | JCAMP_SUFFIXES and is_chromatography_path(Path(root, name))]
    return found


def same_sample(first: str, second: str) -> bool:
    """Whether two names are one sample's, written loosely: capitals, spaces, dashes and underscores set aside."""
    plain = [re.sub(r"[^a-z0-9]+", "", name.lower()) for name in (first, second)]
    return bool(plain[0]) and plain[0] == plain[1]


def similar_sample(first: str, second: str) -> bool:
    """Whether one name holds the other, written loosely ("XY-2-17" and "xy_2_17 crude"): a guess for the chemist to
    confirm, never taken without a question."""
    plain = sorted((re.sub(r"[^a-z0-9]+", "", name.lower()) for name in (first, second)), key=len)
    return len(plain[0]) >= 4 and plain[0] in plain[1]


def run_choice(found: list[dict], names) -> tuple[list[int], bool]:
    """Which of several runs (``runs``) to add where one was expected, and whether that is sure: ``(indexes, sure)``.

    A sequence often holds other reactions' samples, blanks and standards. The one run named like the target
    (``names``: the timepoint's, the experiment's) is taken, and so is the only one the sequence calls a sample;
    otherwise nothing is sure, and the runs named like the target are the first guess for the question to the chemist."""
    alike = [index for index, run in enumerate(found) if any(same_sample(run["name"], name) for name in names)]
    samples = [index for index, run in enumerate(found) if run["type"].lower() == "sample"]
    if len(alike) == 1 or len(samples) != 1:
        return alike, len(alike) == 1
    return samples, True


# ---- shared binning & direct-MS helpers ---------------------------------------------------------------

def _bin_scans_to_detectors(scans_by_polarity: dict[str, list[tuple[float, np.ndarray, np.ndarray]]],
                            name_prefix: str = "MS") -> list[dict]:
    """Bin per-scan (time_min, mz, intensity) tuples into standard 2D (time, mz) detector dicts."""
    detectors = []
    for polarity, scans in sorted(scans_by_polarity.items()):
        scans = [s for s in scans if s[0] is not None and np.isfinite(s[0]) and len(s[1])]
        if len(scans) < MIN_RUN_POINTS:
            continue
        scans.sort(key=lambda item: item[0])
        times = np.array([s[0] for s in scans], dtype=float)
        if np.ptp(times) <= 0:
            continue
        all_mz = np.concatenate([s[1][(s[1] > 0) & (s[1] <= MAX_MZ) & (s[2] > 0)] for s in scans if len(s[1])])
        if not len(all_mz):
            continue
        lo = max(10.0, float(np.floor(all_mz.min())))
        hi = min(MAX_MZ, float(np.ceil(all_mz.max())))
        if hi <= lo:
            continue
        # Choose 0.1 Da grid when memory <= ~64 MB, else coarsen gently up to 0.25 Da
        span = hi - lo
        step = 0.1 if (len(times) * span * 10 * 4) <= 64 * 1024 * 1024 else 0.2
        n_bins = max(2, int(round(span / step)) + 1)
        labels = lo + np.arange(n_bins, dtype=float) * step
        data = np.zeros((len(times), n_bins), dtype=np.float32)
        for row_idx, (_, mz, inten) in enumerate(scans):
            keep = (mz >= lo) & (mz <= hi) & (inten > 0) & np.isfinite(mz) & np.isfinite(inten)
            if not np.any(keep):
                continue
            bins = np.clip(np.rint((mz[keep] - lo) / step).astype(int), 0, n_bins - 1)
            np.add.at(data[row_idx], bins, inten[keep])
        pol = polarity if polarity in ("+", "-") else None
        det_name = f"{name_prefix} {pol}" if pol else name_prefix
        detectors.append({"name": det_name, "kind": "MS", "polarity": pol, "time_min": times,
                          "labels": labels, "data": data, "unit": None, "mode": None})
    return detectors


def _summarize_ions(mz: np.ndarray, intensity: np.ndarray, *, polarity: str | None = None,
                    retention_time_min: float | None = None, most: int = 25, relative_floor: float = 0.02) -> list[dict]:
    """Extract the strongest non-13C-satellite ions from one summed or single mass spectrum."""
    mz = np.asarray(mz, dtype=float)
    intensity = np.asarray(intensity, dtype=float)
    keep = np.isfinite(mz) & np.isfinite(intensity) & (mz > 0) & (mz <= MAX_MZ) & (intensity > 0)
    mz, intensity = mz[keep], intensity[keep]
    if not len(mz):
        return []
    order = np.argsort(intensity)[::-1]
    top = float(intensity[order[0]])
    picked = []
    for idx in order:
        val_mz, val_int = float(mz[idx]), float(intensity[idx])
        if val_int < relative_floor * top and len(picked) >= 5:
            break
        if any(abs(val_mz - other["mz"]) <= 0.3 for other in picked):
            continue
        picked.append({"mz": round(val_mz, 4), "intensity": val_int, "relative_intensity": val_int / top,
                       "retention_time_min": retention_time_min, "polarity": polarity or "?"})
        if len(picked) >= most:
            break
    ions = []
    for ion in picked:
        is_c13 = any(carbon_isotope_peak(ion["mz"], ion["intensity"], other["mz"], other["intensity"]) for other in picked)
        if not is_c13:
            ions.append(ion)
    return ions


def _looks_high_res(mz_values) -> bool:
    vals = [float(v) for v in mz_values if np.isfinite(v)]
    if len(vals) < 2:
        return False
    # High-res centroids are not quantized to 0.1 Da steps
    fracs = [abs(v * 10 - round(v * 10)) for v in vals[:20]]
    return sum(f > 0.015 for f in fracs) >= max(2, len(fracs) // 3)


def _clean_detector(det: dict) -> dict | None:
    """Ensure finite, monotonically sorted time_min and 2D data array."""
    time = np.asarray(det["time_min"], dtype=float)
    data = np.asarray(det["data"], dtype=float)
    if data.ndim == 1:
        data = data[:, None]
    if len(time) != data.shape[0] or len(time) < MIN_RUN_POINTS or data.shape[1] < 1:
        return None
    valid = np.isfinite(time)
    if not np.all(valid):
        time, data = time[valid], data[valid]
    if len(time) < MIN_RUN_POINTS:
        return None
    if not np.all(np.diff(time) >= 0):
        order = np.argsort(time)
        time, data = time[order], data[order]
    data = np.nan_to_num(data, nan=0.0, posinf=0.0, neginf=0.0)
    labels = np.asarray(det["labels"], dtype=float)
    if len(labels) != data.shape[1]:
        labels = np.arange(data.shape[1], dtype=float)
    return dict(det, time_min=time, labels=labels, data=data)


# ---- vendor & open format readers ---------------------------------------------------------------------

def _read_agilent_d(path: Path) -> dict:
    from . import chemstation

    if (path / "AcqData").is_dir() and not any(path.glob("*.uv")) and not any(path.glob("*.ms")) and not (path / "data.ms").is_file():
        # MassHunter .D folder
        meta = {"technique": "LC-MS", "ionization": "ESI"}
        sample_xml = path / "AcqData" / "sample_info.xml"
        if sample_xml.is_file():
            try:
                root = ElementTree.fromstring(sample_xml.read_text(encoding="utf-8", errors="ignore"))
                for field in root.iter("Field"):
                    name = (field.findtext("Name") or "").strip().lower()
                    val = (field.findtext("Value") or "").strip()
                    if name == "sample name" and val:
                        meta["sample"] = val
                    elif name == "acq time" and val:
                        meta["date"] = val
            except ElementTree.ParseError:
                pass
        # Try rainbow as a best-effort reader in case MassHunter folder has compatible DAD/MS files
        try:
            run = chemstation.read_run(path)
            run["metadata"] = {**meta, **(run.get("metadata") or {})}
            return {"kind": "run", "run": run}
        except BridgeError:
            raise BridgeError(
                f"{path.name} is an Agilent MassHunter .D folder whose proprietary binary AcqData files cannot be read directly. "
                "Export it as .mzML (from MassHunter Qualitative Analysis or ProteoWizard msconvert) and drop the .mzML file here."
            )

    run = chemstation.read_run(path)
    polarity = chemstation.read_polarity(path)
    has_data_ms = (path / "data.ms").is_file() or any(d["name"].lower() == "data.ms" for d in run["detectors"])
    has_ms = any(d["kind"] == "MS" for d in run["detectors"])
    has_uv = any(d["kind"] == "UV" for d in run["detectors"])
    has_fid = any(d["kind"] == "other" and "fid" in d["name"].lower() for d in run["detectors"])

    technique = "GC-MS" if has_data_ms else ("GC" if has_fid and not has_uv and not has_ms else ("LC-MS" if has_ms else "HPLC"))
    ionization = "EI" if technique == "GC-MS" else ("ESI" if has_ms else None)
    for det in run["detectors"]:
        if det["kind"] == "MS":
            det.setdefault("polarity", "+" if ionization == "EI" else polarity)
    meta = dict(run.get("metadata") or {})
    meta.setdefault("technique", technique)
    if ionization:
        meta.setdefault("ionization", ionization)
    run["metadata"] = meta
    return {"kind": "run", "run": run}


def _read_waters_raw(path: Path) -> dict:
    import rainbow

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            folder = rainbow.read(str(path))
    except Exception as error:
        raise BridgeError(f"{path.name} could not be read as a Waters .raw folder ({error}).") from error

    header_text = ""
    for candidate in ("_HEADER.TXT", "_header.txt", "_INLET.INF", "_inlet.inf"):
        fp = path / candidate
        if fp.is_file():
            header_text += "\n" + fp.read_text(encoding="latin-1", errors="ignore")
    low_hdr = header_text.lower()
    is_uplc = "acquity" in low_hdr or "uplc" in low_hdr
    is_ei = "ei+" in low_hdr or "electron" in low_hdr

    # Parse per-function polarity / lockmass hints from _HEADER.TXT if present
    func_polarities: dict[str, str] = {}
    lockmass_funcs: set[str] = set()
    for match in re.finditer(r"Function\s+(\d+)\s*[:\-]\s*(.+)", header_text, re.I):
        fnum, desc = int(match.group(1)), match.group(2).lower()
        key = f"_func{fnum:03d}.dat"
        if "lock" in desc or "reference" in desc or "calibrat" in desc:
            lockmass_funcs.add(key)
        if "es-" in desc or "negative" in desc or "apci-" in desc:
            func_polarities[key] = "-"
        elif "es+" in desc or "positive" in desc or "ei+" in desc or "apci+" in desc:
            func_polarities[key] = "+"

    detectors = []
    for item in folder.datafiles:
        name_low = item.name.lower()
        if name_low in lockmass_funcs:
            continue
        data = np.asarray(item.data)
        if data.ndim == 1:
            data = data[:, None]
        if data.ndim != 2 or len(item.xlabels) < MIN_RUN_POINTS:
            continue
        kind = item.detector if item.detector in ("UV", "MS") else "other"
        labels = np.asarray(item.ylabels, dtype=float) if kind != "other" and len(item.ylabels) == data.shape[1] else np.arange(data.shape[1], dtype=float)
        pol = func_polarities.get(name_low)
        if kind == "MS" and pol is None:
            pol = "+" if is_ei else ("+" if "es+" in low_hdr and "es-" not in low_hdr else ("-" if "es-" in low_hdr and "es+" not in low_hdr else None))
        cleaned = _clean_detector({"name": item.name, "kind": kind, "polarity": pol,
                                   "time_min": np.asarray(item.xlabels, dtype=float), "labels": labels,
                                   "data": data, "unit": item.metadata.get("unit"), "mode": item.metadata.get("acquisition_mode")})
        if cleaned is not None:
            detectors.append(cleaned)
    if not detectors:
        raise BridgeError(f"{path.name} holds no readable Waters detector signal.")
    has_ms = any(d["kind"] == "MS" for d in detectors)
    technique = "GC-MS" if is_ei and has_ms else ("UPLC-MS" if is_uplc and has_ms else ("UPLC" if is_uplc else ("LC-MS" if has_ms else "HPLC")))
    meta = dict(folder.metadata or {})
    meta.setdefault("technique", technique)
    if has_ms:
        meta.setdefault("ionization", "EI" if is_ei else "ESI")
    return {"kind": "run", "run": {"source": path.name, "detectors": detectors, "metadata": meta}}


def _read_mzml_full(path: Path) -> dict:
    from . import mzml as mzml_mod

    TIME_ARRAY = "MS:1000595"
    UV_CHROM = {"MS:1000812", "MS:1000813", "MS:1000627"}   # absorption / wavelength chromatograms
    TIC_BPC = {"MS:1000235", "MS:1000628"}
    EI_ACCESSION = "MS:1000389"

    groups: dict[str, dict] = {}
    scans_by_pol: dict[str, list[tuple[float, np.ndarray, np.ndarray]]] = {}
    uv_chroms: list[dict] = []
    other_chroms: list[dict] = []
    tic_chroms: list[dict] = []
    is_ei = False
    ms1_count = 0

    def _decode_array(element):
        params = mzml_mod._parameters(element, groups)
        if mzml_mod.MZ in params:
            kind = "mz"
        elif mzml_mod.INTENSITY in params:
            kind = "intensity"
        elif TIME_ARRAY in params:
            kind = "time"
        else:
            return None, None, params
        dtype = next((mzml_mod.TYPES[k] for k in mzml_mod.TYPES if k in params), None)
        if dtype is None or not (mzml_mod.ZLIB in params or mzml_mod.UNCOMPRESSED in params):
            raise BridgeError("This mzML file stores its arrays with a compression this app does not read (for example "
                              "MS-Numpress). Export it again with zlib or no compression.")
        raw = base64.b64decode(next((child.text or "" for child in element if mzml_mod._name(child) == "binary"), ""))
        arr = np.frombuffer(zlib.decompress(raw) if mzml_mod.ZLIB in params else raw, dtype=dtype).astype(float)
        return kind, arr, params

    try:
        for _, element in ElementTree.iterparse(str(path), events=("end",)):
            tag = mzml_mod._name(element)
            if tag == "referenceableParamGroup":
                groups[element.get("id")] = mzml_mod._parameters(element, {})
            elif tag == "cvParam":
                if element.get("accession") == EI_ACCESSION or "electron ionization" in (element.get("name") or "").lower():
                    is_ei = True
            elif tag == "spectrum":
                params = mzml_mod._parameters(element, groups)
                if mzml_mod.MS_LEVEL in params and params[mzml_mod.MS_LEVEL].get("value") == "1":
                    time_el = next((item for item in element.iter() if mzml_mod._name(item) == "cvParam" and item.get("accession") == mzml_mod.START_TIME), None)
                    minutes = (float(time_el.get("value")) / (60.0 if time_el.get("unitAccession") == mzml_mod.SECONDS else 1.0)) if time_el is not None else None
                    arrs = {}
                    for item in element.iter():
                        if mzml_mod._name(item) == "binaryDataArray":
                            k, v, _ = _decode_array(item)
                            if k is not None:
                                arrs[k] = v
                    mz_arr, int_arr = arrs.get("mz"), arrs.get("intensity")
                    if mz_arr is None or int_arr is None or len(mz_arr) != len(int_arr):
                        raise BridgeError("An MS1 scan in this mzML file has no matching m/z and intensity arrays.")
                    pol = "-" if mzml_mod.NEGATIVE in params else "+" if mzml_mod.POSITIVE in params else ("+" if is_ei else "?")
                    scans_by_pol.setdefault(pol, []).append((minutes, mz_arr, int_arr))
                    ms1_count += 1
                element.clear()
            elif tag == "chromatogram":
                params = mzml_mod._parameters(element, groups)
                cid = element.get("id") or "chromatogram"
                arrs, time_sec = {}, False
                for item in element.iter():
                    if mzml_mod._name(item) == "binaryDataArray":
                        k, v, p = _decode_array(item)
                        if k is not None:
                            arrs[k] = v
                            if k == "time" and TIME_ARRAY in p and p[TIME_ARRAY].get("unitAccession") == mzml_mod.SECONDS:
                                time_sec = True
                t_arr, y_arr = arrs.get("time"), arrs.get("intensity")
                if t_arr is not None and y_arr is not None and len(t_arr) == len(y_arr) and len(t_arr) >= MIN_RUN_POINTS:
                    t_min = t_arr / 60.0 if time_sec else t_arr
                    if any(acc in params for acc in UV_CHROM) or "uv" in cid.lower() or "dad" in cid.lower() or "pda" in cid.lower():
                        wl_match = re.search(r"(\d{3}(?:\.\d+)?)\s*nm", cid, re.I)
                        wl = float(wl_match.group(1)) if wl_match else 254.0
                        det = _clean_detector({"name": cid, "kind": "UV", "polarity": None, "time_min": t_min,
                                               "labels": np.array([wl]), "data": y_arr[:, None], "unit": "mAU", "mode": None})
                        if det:
                            uv_chroms.append(det)
                    elif any(acc in params for acc in TIC_BPC) or cid.upper() in ("TIC", "BPC"):
                        det = _clean_detector({"name": cid, "kind": "other", "polarity": None, "time_min": t_min,
                                               "labels": np.array([0.0]), "data": y_arr[:, None], "unit": None, "mode": None})
                        if det:
                            tic_chroms.append(det)
                    else:
                        det = _clean_detector({"name": cid, "kind": "other", "polarity": None, "time_min": t_min,
                                               "labels": np.array([0.0]), "data": y_arr[:, None], "unit": None, "mode": None})
                        if det:
                            other_chroms.append(det)
                element.clear()
    except BridgeError:
        raise
    except (ElementTree.ParseError, OSError, ValueError, zlib.error) as error:
        raise BridgeError(f"{path.name} could not be read as an mzML file ({error}).") from error

    ms_detectors = _bin_scans_to_detectors(scans_by_pol, name_prefix="MS")
    detectors = uv_chroms + other_chroms + ms_detectors
    if not detectors and tic_chroms and ms1_count == 0:
        detectors = tic_chroms[:1]

    if detectors:
        has_ms = bool(ms_detectors)
        technique = "GC-MS" if is_ei and has_ms else ("LC-MS" if has_ms else "HPLC")
        meta = {"technique": technique, **({"ionization": "EI" if is_ei else "ESI"} if has_ms else {})}
        return {"kind": "run", "run": {"source": path.name, "detectors": detectors, "metadata": meta}}

    # Fewer than MIN_RUN_POINTS MS1 scans: preserve exact legacy mzml.read_ions behavior
    read = mzml_mod.read_ions(path)
    meta = {"technique": "GC-MS" if is_ei else "MS", "ionization": "EI" if is_ei else "ESI",
            "high_resolution": _looks_high_res([ion["mz"] for ion in read["ions"]])}
    return {"kind": "ions", "source": read["source"], "ions": read["ions"], "polarity": None, "metadata": meta}


def _parse_iso_minutes(text: str | None) -> float | None:
    if not text:
        return None
    m = _ISO_DURATION.search(text.strip())
    if not m:
        try:
            return float(text) / 60.0
        except ValueError:
            return None
    hours = float(m.group(1) or 0.0)
    mins = float(m.group(2) or 0.0)
    secs = float(m.group(3) or 0.0)
    return hours * 60.0 + mins + secs / 60.0


def _read_mzxml(path: Path) -> dict:
    scans_by_pol: dict[str, list[tuple[float, np.ndarray, np.ndarray]]] = {}
    is_ei = False
    try:
        for _, element in ElementTree.iterparse(str(path), events=("end",)):
            tag = element.tag.rsplit("}", 1)[-1]
            if tag == "msIonisation":
                val = (element.get("value") or "").lower()
                if "ei" in val or "electron" in val:
                    is_ei = True
            elif tag == "scan":
                if element.get("msLevel") == "1":
                    rt_min = _parse_iso_minutes(element.get("retentionTime"))
                    pol = element.get("polarity")
                    pol = pol if pol in ("+", "-") else ("+" if is_ei else "?")
                    peaks_el = next((c for c in element if c.tag.rsplit("}", 1)[-1] == "peaks"), None)
                    if peaks_el is not None and peaks_el.text:
                        comp = (peaks_el.get("compressionType") or "none").lower()
                        if comp not in ("none", "zlib", ""):
                            raise BridgeError(f"{path.name} uses unsupported mzXML compression ({comp}).")
                        prec = int(peaks_el.get("precision") or 32)
                        dtype = ">f8" if prec == 64 else ">f4"
                        raw = base64.b64decode(peaks_el.text.strip())
                        if comp == "zlib":
                            raw = zlib.decompress(raw)
                        arr = np.frombuffer(raw, dtype=dtype).astype(float)
                        if len(arr) >= 2 and len(arr) % 2 == 0:
                            pairs = arr.reshape(-1, 2)
                            scans_by_pol.setdefault(pol, []).append((rt_min, pairs[:, 0], pairs[:, 1]))
                element.clear()
    except BridgeError:
        raise
    except (ElementTree.ParseError, OSError, ValueError, zlib.error) as error:
        raise BridgeError(f"{path.name} could not be read as an mzXML file ({error}).") from error

    if not any(scans_by_pol.values()):
        raise BridgeError(f"{path.name} holds no MS1 scans.")
    detectors = _bin_scans_to_detectors(scans_by_pol, name_prefix="MS")
    if detectors:
        meta = {"technique": "GC-MS" if is_ei else "LC-MS", "ionization": "EI" if is_ei else "ESI"}
        return {"kind": "run", "run": {"source": path.name, "detectors": detectors, "metadata": meta}}

    # Few scans -> direct MS ions
    ions = []
    for pol, scans in scans_by_pol.items():
        all_mz = np.concatenate([s[1] for s in scans])
        all_int = np.concatenate([s[2] for s in scans])
        ions.extend(_summarize_ions(all_mz, all_int, polarity=pol, retention_time_min=scans[0][0]))
    ions.sort(key=lambda ion: -ion["intensity"])
    meta = {"technique": "GC-MS" if is_ei else "MS", "ionization": "EI" if is_ei else "ESI",
            "high_resolution": _looks_high_res([ion["mz"] for ion in ions])}
    return {"kind": "ions", "source": path.name, "ions": ions[:25], "polarity": None, "metadata": meta}


def _read_netcdf(path: Path) -> dict:
    """Read ANDI-MS (GC-MS / LC-MS) and ANDI-Chromatography (HPLC / GC-FID) NetCDF (.cdf / .nc) files."""
    from scipy.io import netcdf_file

    try:
        with netcdf_file(str(path), "r", mmap=False) as nc:
            attrs = {k: (v.decode("latin-1", errors="ignore") if isinstance(v, bytes) else v) for k, v in nc._attributes.items()}
            vars_ = nc.variables

            # Case A: ANDI-MS
            if "mass_values" in vars_ and "intensity_values" in vars_ and "scan_index" in vars_:
                mass_values = np.asarray(vars_["mass_values"].data, dtype=float)
                intensity_values = np.asarray(vars_["intensity_values"].data, dtype=float)
                scan_index = np.asarray(vars_["scan_index"].data, dtype=int)
                if "point_count" in vars_:
                    point_count = np.asarray(vars_["point_count"].data, dtype=int)
                else:
                    point_count = np.diff(np.append(scan_index, len(mass_values)))
                if "scan_acquisition_time" in vars_:
                    times_min = np.asarray(vars_["scan_acquisition_time"].data, dtype=float) / 60.0
                else:
                    times_min = np.arange(len(scan_index), dtype=float) / 60.0

                ion_mode_str = str(attrs.get("test_ionization_mode") or "").lower()
                pol_str = str(attrs.get("test_ionization_polarity") or "").lower()
                is_ei = "electron" in ion_mode_str or "ei" in ion_mode_str
                pol = "-" if "neg" in pol_str else "+"
                scans = []
                for idx, (start, count) in enumerate(zip(scan_index, point_count)):
                    if count <= 0 or start < 0 or start + count > len(mass_values):
                        continue
                    t = float(times_min[idx]) if idx < len(times_min) else idx / 60.0
                    scans.append((t, mass_values[start:start + count], intensity_values[start:start + count]))
                # a file that does not say how its ions were made is not taken for electron ionization: no ionization is
                # recorded, and its ions are read as the protonated and adduct ions of an LC-MS run
                meta = ({"technique": "GC-MS", "ionization": "EI"} if is_ei else {"technique": "LC-MS", "ionization": "ESI"} if ion_mode_str
                        else {"technique": "MS"})
                if attrs.get("sample_name"):
                    meta["sample"] = str(attrs["sample_name"]).strip()
                detectors = _bin_scans_to_detectors({pol: scans}, name_prefix="MS")
                if detectors:
                    return {"kind": "run", "run": {"source": path.name, "detectors": detectors, "metadata": meta}}
                if not scans:
                    raise BridgeError(f"{path.name} holds no mass-spectrometry scans.")
                all_mz = np.concatenate([s[1] for s in scans])
                all_int = np.concatenate([s[2] for s in scans])
                ions = _summarize_ions(all_mz, all_int, polarity=pol, retention_time_min=scans[0][0])
                return {"kind": "ions", "source": path.name, "ions": ions, "polarity": pol, "metadata": meta}

            # Case B: ANDI-Chromatography (1D HPLC / GC-FID)
            if "ordinate_values" in vars_:
                y = np.asarray(vars_["ordinate_values"].data, dtype=float)
                if "retention_time" in vars_ and len(vars_["retention_time"].data) == len(y):
                    t = np.asarray(vars_["retention_time"].data, dtype=float) / 60.0
                else:
                    delay = float(np.asarray(vars_["actual_delay_time"].data).item()) if "actual_delay_time" in vars_ else 0.0
                    interval = float(np.asarray(vars_["actual_sampling_interval"].data).item()) if "actual_sampling_interval" in vars_ else 1.0
                    t = (delay + np.arange(len(y), dtype=float) * interval) / 60.0
                unit = str(attrs.get("detector_unit") or attrs.get("ordinate_axis_label") or "").strip()
                det_name = str(attrs.get("detector_name") or "Chromatogram").strip()
                is_uv = any(w in (unit + " " + det_name).lower() for w in ("au", "uv", "dad", "pda", "nm", "absorb"))
                det = _clean_detector({"name": det_name, "kind": "UV" if is_uv else "other", "polarity": None,
                                       "time_min": t, "labels": np.array([254.0 if is_uv else 0.0]),
                                       "data": y[:, None], "unit": unit or None, "mode": None})
                if det is None:
                    raise BridgeError(f"{path.name} has too few chromatogram points to integrate.")
                meta = {"technique": "HPLC" if is_uv else "GC"}
                return {"kind": "run", "run": {"source": path.name, "detectors": [det], "metadata": meta}}

            raise BridgeError(f"{path.name} is a NetCDF file without ANDI-MS or ANDI-Chromatography data arrays.")
    except BridgeError:
        raise
    except Exception as error:
        raise BridgeError(f"{path.name} could not be read as a NetCDF chromatography/MS file ({error}).") from error


def _jcamp_table(path: Path, text: str) -> tuple[dict, np.ndarray, np.ndarray]:
    """A JCAMP-DX file's labels (upper case, without spaces) and its one data table as x and y in the file's units.
    ``(XY..XY)`` tables (PEAK TABLE, XYPOINTS) are pairs; ``XYDATA=(X++(Y..Y))`` is a row of y values after each line's
    first x, evenly spaced from FIRSTX to LASTX. Only numbers written out are read, not the compressed forms."""
    labels, pairs, row = {}, [], []
    form = None
    for raw_line in text.splitlines():
        line = raw_line.split("$$")[0].strip()
        if not line:
            continue
        if line.startswith("##"):
            name, _, value = line[2:].partition("=")
            name = re.sub(r"[\s\-/_.]", "", name).upper()
            labels[name] = value.strip()
            form = ("row" if "++" in value else "pairs") if name in ("PEAKTABLE", "XYDATA", "XYPOINTS") else None
        elif form == "pairs":
            pairs += [(float(x), float(y)) for x, y in re.findall(rf"({_NUMBER})\s*[,;\s]\s*({_NUMBER})", line)]
        elif form == "row":
            if re.search(r"[^\d\s.,;eE+\-]", line):
                raise BridgeError(f"{path.name} holds a compressed JCAMP-DX table, which is not read; export it as a peak "
                                  "table or with the values written out.")
            row += [float(value) for value in re.findall(_NUMBER, line)[1:]]

    def factor(name):
        found = re.match(_NUMBER, labels.get(name, ""))
        return float(found.group()) if found else None

    if row:
        first, last = factor("FIRSTX"), factor("LASTX")
        if first is None or last is None or factor("NPOINTS") not in (None, len(row)):
            raise BridgeError(f"{path.name} gives its JCAMP-DX data as rows of y values that do not fit its FIRSTX, LASTX "
                              "and NPOINTS.")
        return labels, np.linspace(first, last, len(row)), np.array(row) * (factor("YFACTOR") or 1.)
    x, y = (np.array(column, dtype=float) for column in zip(*pairs)) if pairs else (np.empty(0), np.empty(0))
    return labels, x * (factor("XFACTOR") or 1.), y * (factor("YFACTOR") or 1.)


def _read_jcamp_ms(path: Path) -> dict:
    """A JCAMP-DX mass spectrum as ions, or a JCAMP-DX chromatogram (DATA TYPE without "MASS") as a run of one
    detector, its x axis the time (in seconds when XUNITS says so, else minutes)."""
    text = path.read_text(encoding="utf-8", errors="ignore")
    is_ei = bool(re.search(r"##\.?IONIZATION\s*MODE\s*=\s*.*EI", text, re.I) or "70 EV" in text.upper())
    pol = "-" if re.search(r"##\.?IONIZATION\s*MODE\s*=\s*.*NEG", text, re.I) else "+"
    labels, mz_list, int_list = _jcamp_table(path, text)
    kind = labels.get("DATATYPE", "").upper()
    if "CHROM" in kind and "MASS" not in kind:
        units = (labels.get("YUNITS", "") + " " + labels.get("TITLE", "")).lower()
        is_uv = any(word in units for word in ("mau", "absorb", "uv"))
        det = _clean_detector({"name": "UV" if is_uv else "Signal", "kind": "UV" if is_uv else "other", "polarity": None,
                               "time_min": mz_list / 60. if "SEC" in labels.get("XUNITS", "").upper() else mz_list,
                               "labels": np.array([254.0 if is_uv else 0.0]), "data": int_list[:, None],
                               "unit": "mAU" if is_uv else None, "mode": None}) if len(mz_list) else None
        if det is None:
            raise BridgeError(f"{path.name} has too few chromatogram points to integrate.")
        return {"kind": "run", "run": {"source": path.name, "detectors": [det], "metadata": {"technique": "HPLC" if is_uv else "GC"}}}
    if not len(mz_list):
        raise BridgeError(f"{path.name} contains no readable JCAMP-DX mass-spectrum peak table.")
    ions = _summarize_ions(mz_list, int_list, polarity=pol)
    meta = {"technique": "GC-MS" if is_ei else "MS", "ionization": "EI" if is_ei else "ESI",
            "high_resolution": _looks_high_res(mz_list)}
    return {"kind": "ions", "source": path.name, "ions": ions, "polarity": pol, "metadata": meta}


def _read_msp(path: Path) -> dict:
    text = path.read_text(encoding="utf-8", errors="ignore")
    blocks = re.split(r"(?m)^(?=Name\s*:)", text)
    scans_by_pol: dict[str, list[tuple[float, np.ndarray, np.ndarray]]] = {}
    all_mz, all_int = [], []
    is_ei = True
    pol = "+"
    for block in blocks:
        block = block.strip()
        if not block:
            continue
        rt_min = None
        in_peaks = False
        mzs, ints = [], []
        for line in block.splitlines():
            s = line.strip()
            if not s:
                continue
            low = s.lower()
            if not in_peaks:
                if low.startswith("precursormz:") or low.startswith("precursor_type:"):
                    is_ei = False
                elif low.startswith("ion_mode:") or low.startswith("polarity:"):
                    if "neg" in low or "-" in s.split(":", 1)[1]:
                        pol = "-"
                elif low.startswith("rt:") or low.startswith("retention_time:") or low.startswith("retentiontime:"):
                    m = re.search(r"(\d+(?:\.\d+)?)", s.split(":", 1)[1])
                    if m:
                        rt_min = float(m.group(1))
                elif low.startswith("num peaks:"):
                    in_peaks = True
            else:
                for pair in re.findall(rf"({_NUMBER})\s+({_NUMBER})", s):
                    mzs.append(float(pair[0]))
                    ints.append(float(pair[1]))
        if mzs:
            all_mz.extend(mzs)
            all_int.extend(ints)
            if rt_min is not None:
                scans_by_pol.setdefault(pol, []).append((rt_min, np.array(mzs), np.array(ints)))
    if not all_mz:
        raise BridgeError(f"{path.name} holds no readable MSP peak list.")
    detectors = _bin_scans_to_detectors(scans_by_pol, name_prefix="MS")
    meta = {"technique": "GC-MS" if is_ei else "MS", "ionization": "EI" if is_ei else "ESI",
            "high_resolution": _looks_high_res(all_mz)}
    if detectors:
        return {"kind": "run", "run": {"source": path.name, "detectors": detectors, "metadata": meta}}
    ions = _summarize_ions(np.array(all_mz), np.array(all_int), polarity=pol)
    return {"kind": "ions", "source": path.name, "ions": ions, "polarity": pol, "metadata": meta}


def _read_mgf(path: Path) -> dict:
    text = path.read_text(encoding="utf-8", errors="ignore")
    ions_raw = []
    pol = "+"
    for block in re.findall(r"BEGIN IONS(.*?)END IONS", text, re.S | re.I):
        rt_min = None
        for line in block.splitlines():
            s = line.strip()
            if not s or s.startswith("#"):
                continue
            up = s.upper()
            if up.startswith("PEPMASS="):
                parts = s.split("=", 1)[1].split()
                if parts:
                    ions_raw.append((float(parts[0]), float(parts[1]) if len(parts) > 1 else 1000.0, rt_min))
            elif up.startswith("RTINSECONDS="):
                try:
                    rt_min = float(s.split("=", 1)[1]) / 60.0
                except ValueError:
                    pass
            elif up.startswith("CHARGE=") and "-" in s:
                pol = "-"
            else:
                parts = s.split()
                if len(parts) >= 2:
                    try:
                        ions_raw.append((float(parts[0]), float(parts[1]), rt_min))
                    except ValueError:
                        pass
    if not ions_raw:
        raise BridgeError(f"{path.name} holds no readable MGF ions.")
    mzs = np.array([x[0] for x in ions_raw])
    ints = np.array([x[1] for x in ions_raw])
    ions = _summarize_ions(mzs, ints, polarity=pol, retention_time_min=ions_raw[0][2])
    meta = {"technique": "MS", "ionization": "ESI", "high_resolution": _looks_high_res(mzs)}
    return {"kind": "ions", "source": path.name, "ions": ions, "polarity": pol, "metadata": meta}


def _read_text_table(path: Path) -> dict:
    """Read Shimadzu LabSolutions ASCII or explicitly headered chromatogram / MS .csv/.tsv/.txt files."""
    text = path.read_text(encoding="utf-8", errors="ignore")
    lines = text.splitlines()
    mode = None   # "chrom" or "ms"
    time_in_sec = False
    is_uv = False
    columns = (0, 1)   # where x and y stand in a row: by the header's names when the file has a header row
    xs, ys = [], []
    for raw in lines:
        s = raw.strip()
        if not s or s.startswith("#"):
            continue
        low = s.lower()
        if low.startswith("[") and low.endswith("]"):
            if "ms spectrum" in low:
                mode = "ms"
            elif any(k in low for k in ("chromatogram", "pda", "fid")):
                mode = "chrom"
                is_uv = "pda" in low or "lc" in low or "uv" in low
            continue
        # a row parted by tabs or semicolons writes its decimals with a comma where the computer that made it does
        decimal_comma = "\t" in s or ";" in s
        parts = [p.strip().strip('"').strip("'") for p in re.split(r"[\t;]+" if decimal_comma else r"[\t,;]+", s) if p.strip()]
        if len(parts) < 2:
            continue
        if mode is None:
            masses, times, signals = ([i for i, p in enumerate(parts) if pattern.match(p)] for pattern in (_MZ_COL, _TIME_COL, _INT_COL))
            if signals and (masses or times):
                if len(signals) > 1 or len(masses) + len(times) > 1:
                    raise BridgeError(f"{path.name} has a header this app cannot read one trace from ({', '.join(parts)}): it needs "
                                      "one time or m/z column and one signal column. Keep those two columns and import it again.")
                mode, columns = ("ms" if masses else "chrom"), ((masses or times)[0], signals[0])
                time_in_sec = any("sec" in p.lower() or "(s)" in p.lower() for p in parts)
                is_uv = bool(times) and any(w in low for w in ("mau", "au", "absorb", "uv"))
                continue
        if mode is not None and len(parts) > max(columns):
            try:
                x, y = (float(parts[column].replace(",", "." if "." not in parts[column] else "") if decimal_comma else parts[column])
                        for column in columns)
                xs.append(x)
                ys.append(y)
            except ValueError:
                continue
    if not xs:
        raise BridgeError(f"{path.name} holds no readable chromatography or mass-spectrometry data rows.")
    x_arr, y_arr = np.array(xs, dtype=float), np.array(ys, dtype=float)
    if mode == "chrom":
        t_min = x_arr / 60.0 if time_in_sec else x_arr
        det = _clean_detector({"name": "UV" if is_uv else "Signal", "kind": "UV" if is_uv else "other", "polarity": None,
                               "time_min": t_min, "labels": np.array([254.0 if is_uv else 0.0]),
                               "data": y_arr[:, None], "unit": "mAU" if is_uv else None, "mode": None})
        if det is None:
            raise BridgeError(f"{path.name} has too few chromatogram points to integrate.")
        return {"kind": "run", "run": {"source": path.name, "detectors": [det], "metadata": {"technique": "HPLC" if is_uv else "GC"}}}
    ions = _summarize_ions(x_arr, y_arr, polarity="+")
    meta = {"technique": "MS", "ionization": "ESI", "high_resolution": _looks_high_res(x_arr)}
    return {"kind": "ions", "source": path.name, "ions": ions, "polarity": None, "metadata": meta}


def read_chromatography(path: Path) -> dict:
    """Read any supported chromatography or mass-spectrometry file/folder into ``{'kind': 'run', 'run': ...}`` or ``{'kind': 'ions', ...}``."""
    from . import openlab

    path = Path(path)
    suffix = path.suffix.lower()
    if suffix == ".rslt" or (suffix == ".dx" and path.is_file() and open(path, "rb").read(2) == b"PK") or openlab.is_result_set(path):
        run = openlab.read_run(path)
        has_ms = any(d["kind"] == "MS" for d in run["detectors"])
        meta = dict(run.get("metadata") or {})
        meta.setdefault("technique", "LC-MS" if has_ms else "HPLC")
        if has_ms:
            meta.setdefault("ionization", "ESI")
        run["metadata"] = meta
        return {"kind": "run", "run": run}
    if path.is_dir() and suffix == ".d":
        return _read_agilent_d(path)
    if path.is_dir() and suffix == ".raw":
        return _read_waters_raw(path)
    if suffix == ".mzml":
        return _read_mzml_full(path)
    if suffix == ".mzxml":
        return _read_mzxml(path)
    if suffix in (".cdf", ".nc"):
        return _read_netcdf(path)
    if suffix in JCAMP_SUFFIXES:
        return _read_jcamp_ms(path)
    if suffix == ".msp":
        return _read_msp(path)
    if suffix == ".mgf":
        return _read_mgf(path)
    if suffix in TEXT_SNIFF_SUFFIXES:
        return _read_text_table(path)
    raise BridgeError(f"{path.name} is not a chromatography or mass-spectrometry format this app reads.")
