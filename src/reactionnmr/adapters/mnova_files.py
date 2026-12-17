"""Processed spectra from a Mestrelab Mnova document (.mnova), read without Mnova.

The format is not documented; what is used here was worked out from documents written by Mnova 14
from Bruker data, and checked point for point against spectra Mnova itself exported from them.

- Each spectrum is stored as the instrument's parameter files (zlib-compressed text: acqus, procs
  and, for 2D, acqu2s and proc2s) followed by the processed points as one JPEG 2000 codestream,
  1 x N for a 1D spectrum and rows x columns for a 2D one. A 2D spectrum's side traces come before
  it as codestreams of their own.
- Twelve to four bytes before a codestream lie its lowest and highest intensity as big-endian floats.
- The codestream declares 28-bit unsigned samples but holds the intensities scaled to 0 .. 2**28
  without the level shift a decoder undoes, so a standard decode clips every point above half
  height. Declaring two more bits before decoding leaves room for them (``_decode``).
- The ppm positions of an axis's first and last points, as referenced in Mnova, stand at the start
  of the spectrum's item as big-endian doubles: the width, then after a four-byte integer the low
  end and the high end (``_axis_blocks``). A 2D spectrum's F1 record follows its F2 record directly (36 bytes on).
- Data TopSpin converted from another instrument (Varian) carries AXNUC 'off', procs that no longer describe the stored
  points, and no acqu2s: the nucleus is then the acquisition channel at the axis's frequency (``_nucleus``), the width
  the acquired one (acqus SW), and F1 the record after F2's.
"""
from __future__ import annotations

import re
import struct
import zlib
from pathlib import Path

import numpy as np

from ..models import BridgeError
from .instrument_files import SOLVENTS, _acquisition, _axis_record, experiment_kind

MAGIC = b"Mestrelab Research"
CODESTREAM = b"\xff\x4f\xff\x51"   # JPEG 2000 start of codestream, then the size marker
EXPORT = "In Mnova, save each spectrum as JCAMP-DX (File > Save As, .jdx) and add those files."


def _value(text: str, name: str) -> str:
    found = re.search(r"##\$" + re.escape(name) + r"= *(.+)", text)
    return found.group(1).strip().strip("<>") if found else ""


def _nucleus(proc: str, acqus: str) -> str:
    """An axis's nucleus: its AXNUC, or, where that is unset or 'off' (data TopSpin converted from another instrument),
    the acquisition channel whose frequency is nearest the axis's SF."""
    named = _value(proc, "AXNUC")
    if named and named != "off":
        return named
    frequency = float(_value(proc, "SF") or "nan")
    channels = [(abs(float(_value(acqus, f"SFO{i}") or "nan") - frequency), _value(acqus, f"NUC{i}")) for i in range(1, 9)]
    channels = [(gap, nucleus) for gap, nucleus in channels if nucleus not in ("", "off") and np.isfinite(gap)]
    return min(channels)[1] if channels else _value(acqus, "NUC1")


VARIAN_NUCLEI = {"H1": "1H", "C13": "13C", "F19": "19F", "P31": "31P", "N15": "15N"}
VARIAN_SOLVENTS = {"cdcl3": "CDCl3", "cd2cl2": "CD2Cl2", "dmso": "DMSO-d6", "cd3od": "CD3OD", "d2o": "D2O",
                   "acetone": "acetone-d6", "c6d6": "C6D6", "benzene": "C6D6", "cd3cn": "CD3CN", "thf": "THF-d8"}


def _procpar(text: str) -> dict:
    """A Varian procpar's first value of each parameter, quotes removed ("tn": "H1", "sfrq": "599.497817")."""
    found = {}
    for match in re.finditer(r"^([A-Za-z]\w*) [^\n]*\n\d+ ([^\n]*)", text, re.M):
        found.setdefault(match.group(1), match.group(2).strip().strip('"'))
    return found


def _origin(texts: list[str], number: int) -> str:
    """A spectrum's "sample folder/experiment" when no title block names it: from the path TopSpin wrote in acqus
    ("$$ W:/.../XY-3-1 BF4/10/acqus" gives "XY-3-1 BF4/10"), or for Varian data its sample name, else the day it ran
    ("Varian 2021-09-30/<n>"), so that spectra of one sample and session keep to one timepoint. "" when neither."""
    acqus = [text for text in texts if "##$PULPROG" in text]
    path = re.search(r"^\$\$ (.+)/(\d+)/acqus\s*$", acqus[-1], re.M) if acqus else None
    if path:
        return f"{path.group(1).replace(chr(92), '/').rsplit('/', 1)[-1].strip()}/{path.group(2)}"
    procpar = next((_procpar(text) for text in reversed(texts) if re.search(r"^seqfil ", text, re.M)), None)
    if procpar:
        run = procpar.get("time_run", "")
        return f"{procpar.get('samplename') or 'Varian ' + (f'{run[:4]}-{run[4:6]}-{run[6:8]}' if len(run) >= 8 else 'run')}/{number}"
    return ""


def _parameters(text: str) -> dict:
    """A parameter file's text as the Bruker reader reads acqus (nmrglue), arrays such as D and P as lists."""
    import io

    from nmrglue.fileio.bruker import parse_jcamp_file
    return parse_jcamp_file(io.StringIO(text), {"_coreheader": [], "_comments": []})


def _texts(raw: bytes, start: int, stop: int) -> list[str]:
    """The zlib-compressed text blocks between two positions, in file order."""
    view, found, position = memoryview(raw), [], start
    pattern = re.compile(rb"\x78[\x01\x5e\x9c\xda]")   # the four zlib headers
    while True:
        match = pattern.search(raw, position, stop)
        if not match:
            return found
        try:
            worker = zlib.decompressobj()
            text = worker.decompress(view[match.start():stop], 4_000_000)
            if worker.eof and len(text) >= 40:
                found.append(text.decode("latin-1"))
                position = stop - len(worker.unused_data)
                continue
        except zlib.error:
            pass
        position = match.start() + 1


def _axis_blocks(raw: bytes) -> list[tuple[int, float, float]]:
    """(position, low ppm, high ppm) of every axis record in the document, in file order.

    A record is the width as a double, a four-byte integer, then the low and the high end as doubles;
    it is recognised by the width being exactly the difference of the two ends.
    """
    found = []
    for shift in range(8):
        widths = np.frombuffer(raw, dtype=">f8", count=(len(raw) - shift) // 8, offset=shift)
        other = (shift + 4) % 8   # the ends start 12 bytes after the width, on the other 8-byte grid
        ends = np.frombuffer(raw, dtype=">f8", count=(len(raw) - other) // 8, offset=other)
        first = 1 if shift < 4 else 2   # index in ``ends`` of the low end that belongs to widths[0]
        count = min(len(widths), len(ends) - first - 1)
        if count < 1:
            continue
        width, low, high = widths[:count], ends[first:first + count], ends[first + 1:first + 1 + count]
        with np.errstate(invalid="ignore", over="ignore"):
            hits = np.flatnonzero((width > 1e-3) & (width < 1000) & (np.abs(low) < 1000) & (np.abs(high) < 1000)
                                  & (np.abs(high - low - width) < 1e-9))
        found += [(shift + 8 * int(hit), float(low[hit]), float(high[hit])) for hit in hits]
    return sorted(found)


def _decode(stream: bytes) -> np.ndarray:
    """The intensities of one codestream as fractions of the stored range: 0 is the lowest, 1 the highest."""
    import imagecodecs

    # The size marker follows the start marker: its length, capabilities, eight 4-byte sizes, the component
    # count, then one byte per component holding the sample precision minus one.
    if int.from_bytes(stream[40:42], "big") != 1 or stream[42] & 0x80:
        raise ValueError("the spectrum is not stored as one unsigned component")
    precision = stream[42] + 1
    deeper = bytearray(stream)
    deeper[42] = precision + 1   # declares precision + 2 bits; the decoder then adds 2**(precision + 1) and has headroom
    return (imagecodecs.jpeg2k_decode(bytes(deeper)).astype(np.float64) - 2.0 ** (precision + 1)) / 2.0 ** precision


def _varian(raw: bytes, start: int, stored: np.ndarray, procpar: dict, blocks: list, used: set, label: str) -> dict:
    """A spectrum Mnova holds as Varian data (procpar, no Bruker files) as a payload. Its only referenced ppm scale is
    Mnova's own axis records: F2's has the width sw / sfrq, and a 2D map's F1 record, 36 bytes after F2's, has the
    width sw1 in ppm of the observed nucleus (ROESY, COSY: tn at sfrq) or of the decoupled one (HSQC, HMBC: dn at dfrq),
    which of the two telling F1's nucleus."""
    def number(name):
        try:
            return float(procpar.get(name, "nan"))
        except ValueError:
            return float("nan")

    def fits(block, width, points):
        return np.isfinite(width) and abs(block[2] - block[1] - width * (points - 1) / points) < 5e-4 * width

    low, high = struct.unpack(">ff", raw[start - 12:start - 4])
    if not (np.isfinite(low) and np.isfinite(high) and low < high):
        raise BridgeError(f"{label} was left out: its intensity range could not be read. {EXPORT}")
    observed, decoupled = VARIAN_NUCLEI.get(procpar.get("tn", "")), VARIAN_NUCLEI.get(procpar.get("dn", ""))
    channels = [(observed, number("sfrq")), (decoupled, number("dfrq"))]
    sizes = list(reversed(stored.shape)) if stored.shape[0] > 1 else [stored.shape[1]]
    at = {block[0]: block for block in blocks}
    taken = nuclei = frequencies = None
    for block in reversed(blocks):
        if block[0] >= start or block in used or not observed or not fits(block, number("sw") / channels[0][1], sizes[0]):
            continue
        if len(sizes) == 1:
            taken, nuclei, frequencies = [block], [observed], [channels[0][1]]
            break
        after = at.get(block[0] + 36)
        channel = next(((nucleus, frequency) for nucleus, frequency in channels if nucleus and after and after not in used
                        and fits(after, number("sw1") / frequency, sizes[1])), None)
        if channel:
            taken, nuclei, frequencies = [block, after], [observed, channel[0]], [channels[0][1], channel[1]]
            break
    if not taken:
        raise BridgeError(f"{label} was left out: Mnova's own axis of this Varian spectrum was not found, so its ppm scale "
                          f"is unknown. {EXPORT}")
    sequence = procpar.get("seqfil", "")
    kind = experiment_kind(nuclei, sequence)
    if kind is None:
        raise BridgeError(f"{label} was left out: {len(sizes)}D {' / '.join(nuclei)} data with pulse sequence "
                          f"'{sequence or 'unknown'}' is not an experiment type this app compares.")
    used.update(taken)
    from datetime import datetime, timezone
    try:   # the instrument's local time, read as this computer's zone: Varian keeps no zone
        when = datetime.strptime(procpar.get("time_run", ""), "%Y%m%dT%H%M%S").astimezone(timezone.utc).isoformat(timespec="seconds")
    except ValueError:
        when = None
    finite = {name: number(name) if np.isfinite(number(name)) else None for name in ("d1", "at", "nt", "pw")}
    seq = sequence.lower()
    mix_key = "mixR" if "roesy" in seq else "mixN" if "noesy" in seq else "mixT" if any(w in seq for w in ("tocsy", "mlev", "dipsi")) else None
    mix = number(mix_key) if mix_key else float("nan")
    if not (np.isfinite(mix) and mix > 0):
        mix = number("mix")
    mixing = round(float(mix), 6) if np.isfinite(mix) and mix > 0 else None
    solvent = procpar.get("solvent", "")
    data = low + stored * (high - low)
    return {"kind": kind, "name": f"{label} {kind}", "source_name": label,
            "solvent": VARIAN_SOLVENTS.get(solvent.lower(), solvent) or None,
            "acquisition": {"acquired_at": when, "relaxation_delay_s": finite["d1"], "acquisition_time_s": finite["at"],
                            "pulse_program": sequence, "scans": finite["nt"], "pulse_p0_us": None, "pulse_p1_us": finite["pw"],
                            "carrier_ppm": None, "proton_decoupled": None,
                            **({"mixing_time_s": mixing} if mixing is not None else {})},
            "axes": [_axis_record(nucleus, np.linspace(block[2], block[1], points), frequency, "Mnova")
                     for nucleus, block, points, frequency in zip(nuclei, taken, sizes, frequencies)],
            "data": data.ravel() if len(sizes) == 1 else data,
            "processing": {"source": "Mnova document, as processed in Mnova (Varian data)", "pulse_program": sequence,
                           "signed": True, "referenced_in_mnova": True}}


def _spectrum(raw: bytes, start: int, end: int, texts: list[str], blocks: list, used: set, label: str) -> dict:
    """One codestream with the parameter files before it as a payload for ``AnalysisController.add_experiment``.

    ``referenced_in_mnova`` in its processing record says whether the ppm scale is the one Mnova stored;
    otherwise it is the one TopSpin wrote and a reference set in Mnova is not applied.
    """
    try:
        stored = _decode(raw[start:end])
    except Exception as error:   # imagecodecs raises its own exception types per codec
        raise BridgeError(f"{label} could not be decoded ({error}). {EXPORT}") from error
    dimensions = 1 if stored.shape[0] == 1 else 2
    procs = [text for text in texts if "##$SI=" in text and "##$OFFSET" in text][-dimensions:]
    acqus = [text for text in texts if "##$PULPROG" in text][-dimensions:]
    if len(procs) < dimensions or not acqus:
        procpar = next((_procpar(text) for text in reversed(texts) if re.search(r"^seqfil ", text, re.M)), None)
        if procpar is None:
            raise BridgeError(f"{label} was left out: it carries neither Bruker nor Varian parameter files. {EXPORT}")
        return _varian(raw, start, stored, procpar, blocks, used, label)
    low, high = struct.unpack(">ff", raw[start - 12:start - 4])
    if not (np.isfinite(low) and np.isfinite(high) and low < high):
        raise BridgeError(f"{label} was left out: its intensity range could not be read. {EXPORT}")
    nuclei = [_nucleus(text, acqus[0]) for text in procs]
    pulse_program = _value(acqus[0], "PULPROG")
    kind = experiment_kind(nuclei, pulse_program)
    if kind is None:
        raise BridgeError(f"{label} was left out: {dimensions}D {' / '.join(nuclei)} data with pulse program "
                          f"'{pulse_program or 'unknown'}' is not an experiment type this app compares.")
    sizes = list(reversed(stored.shape)) if dimensions == 2 else [stored.shape[1]]
    acquired = acqus if len(acqus) == dimensions else acqus[:1] * dimensions
    taken, stale = [], False
    for proc, acqu, points in zip(procs, acquired, sizes):
        # The item's own axis record: the nearest one before the points with no owner yet whose width is the processed
        # one (procs) or, where procs were left stale by a conversion from another instrument, the acquired one (acqus,
        # when that file is this axis's: its base frequency is the axis's).
        frequency = float(_value(proc, "SF"))
        processed = float(_value(proc, "SW_p")) / frequency
        own_file = abs(float(_value(acqu, "BF1") or "nan") - frequency) < 1e-3 * frequency
        widths = [processed, float(_value(acqu, "SW") or "nan") if own_file else np.nan]
        stale |= bool(np.isfinite(widths[1]) and abs(widths[1] - processed) > .01 * widths[1])
        taken.append(next((block for width in widths if np.isfinite(width) for block in reversed(blocks)
                           if block[0] < start and block not in used and block not in taken
                           and abs(block[2] - block[1] - width * (points - 1) / points) < 5e-4 * width), None))
    if dimensions == 2 and taken[0] and not taken[1]:   # no F1 width on record: Mnova writes F1's record 36 bytes after F2's
        taken[1] = next((block for block in blocks if block[0] == taken[0][0] + 36 and block not in used), None)
    axes = [_axis_record(nucleus, np.linspace(own[2], own[1], points), float(_value(proc, "SF")), "Mnova")
            if own else None for proc, nucleus, points, own in zip(procs, nuclei, sizes, taken)]
    referenced = all(taken)
    if referenced:
        used.update(taken)
    elif stale:
        raise BridgeError(f"{label} was left out: its processing parameters do not match its acquisition and Mnova's "
                          f"own axis was not found, so its ppm scale is unknown. {EXPORT}")
    else:   # a scale from Mnova on one axis and from TopSpin on the other would be worse than either
        axes = [_axis_record(nucleus, float(_value(proc, "OFFSET")) - np.arange(points)
                             * float(_value(proc, "SW_p")) / float(_value(proc, "SF")) / points,
                             float(_value(proc, "SF")), "TopSpin") for proc, nucleus, points in zip(procs, nuclei, sizes)]
    data = low + stored * (high - low)
    solvent = _value(acqus[0], "SOLVENT")
    return {"kind": kind, "name": f"{label} {kind}", "source_name": label, "solvent": SOLVENTS.get(solvent, solvent) or None,
            "acquisition": _acquisition(_parameters(acqus[0]), pulse_program),
            "axes": axes, "data": data.ravel() if dimensions == 1 else data,
            "processing": {"source": "Mnova document, as processed in Mnova", "pulse_program": pulse_program, "signed": True,
                           "referenced_in_mnova": referenced}}


def _same(first: dict, second: dict) -> bool:
    """Whether two payloads are one spectrum shown twice (a side trace, a second page), whatever its display scale."""
    if first["kind"] != second["kind"] or first["data"].shape != second["data"].shape:
        return False
    return float(np.corrcoef(first["data"].ravel(), second["data"].ravel())[0, 1]) > .999999


def read_mnova(path: Path) -> tuple[list[dict], list[str]]:
    """Spectrum payloads from an Mnova document, and the reason for each spectrum left out.

    A spectrum shown more than once in the document is read once, from the copy that carries Mnova's ppm scale.
    """
    raw = path.read_bytes()
    if not raw.startswith(MAGIC):
        raise BridgeError(f"{path.name} is not an Mnova document this app can read. {EXPORT}")
    starts = [match.start() for match in re.finditer(re.escape(CODESTREAM), raw)]
    blocks, used = _axis_blocks(raw), set()
    spectra, skipped, previous_end = [], [], 0
    for number, start in enumerate(starts):
        following = starts[number + 1] if number + 1 < len(starts) else len(raw)
        end = raw.rfind(b"\xff\xd9", start, following) + 2   # JPEG 2000 end of codestream
        if end < start + 2:
            continue
        texts = _texts(raw, previous_end, start)
        previous_end = end
        sample = next((re.search(r"NAME\s+(\S+)\s+EXPNO\s+(\S+)", text) for text in reversed(texts)
                       if "Current Data Parameters" in text), None)
        label = f"{sample.group(1)}/{sample.group(2)}" if sample else (_origin(texts, number + 1) or f"{path.stem} spectrum {number + 1}")
        try:
            spectrum = _spectrum(raw, start, end, texts, blocks, used, label)
        except BridgeError as error:
            if str(error) not in skipped:
                skipped.append(str(error))
            continue
        except (ValueError, struct.error, IndexError) as error:
            skipped.append(f"{label} could not be read from the Mnova document ({error}). {EXPORT}")
            continue
        earlier = next((index for index, item in enumerate(spectra) if _same(item, spectrum)), None)
        if earlier is None:
            spectra.append(spectrum)
        elif spectrum["processing"]["referenced_in_mnova"] and not spectra[earlier]["processing"]["referenced_in_mnova"]:
            spectra[earlier] = spectrum
    if not spectra:
        raise BridgeError(" ".join(skipped) or f"{path.name} holds no processed spectrum this app can read. {EXPORT}")
    return spectra, skipped
