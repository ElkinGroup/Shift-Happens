"""An Agilent ChemStation run folder (.D) as detector traces, read with rainbow-api."""
from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np

from ..models import BridgeError


def read_polarity(path: Path) -> str | None:
    """"+" or "-" when the run's method listing (``ACQ.M/ACQ.TXT``) states the MSD polarity, else None.

    Seen in one public positive-mode run, whose ``ACQ.M/ACQ.MS`` has ``Polarity=0`` beside it; the code of
    negative mode has not been seen, so only the word in the listing is trusted.
    """
    import re

    listing = Path(path) / "ACQ.M" / "ACQ.TXT"
    if not listing.is_file():
        return None
    raw = listing.read_bytes()
    text = raw.decode("utf-16", errors="ignore") if raw[:2] in (b"\xff\xfe", b"\xfe\xff") else raw.decode("latin-1")
    found = {word.lower() for word in re.findall(r"^Polarity\s*:\s*(Positive|Negative)\s*$", text, flags=re.MULTILINE | re.IGNORECASE)}
    return {"positive": "+", "negative": "-"}[found.pop()] if len(found) == 1 else None   # a run that switches states both


def read_run(path: Path) -> dict:
    """The detector signals of a ChemStation .D folder.

    Each detector is {"name", "kind" ("UV", "MS" or "other"), "time_min", "labels" (wavelengths in nm
    or m/z values), "data" (time by label), "unit", "mode"}. OpenLab CDS 2 result sets are read by
    ``adapters.openlab``; MassHunter folders are another format and are not read.
    """
    import rainbow

    path = Path(path)
    if not path.is_dir():
        raise BridgeError(f"{path.name} is not a ChemStation run folder. Choose the folder ending in .D for one injection.")
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            folder = rainbow.read(str(path))
    except Exception as error:   # rainbow raises plain Exceptions for folders it cannot parse
        raise BridgeError(f"{path.name} could not be read as a ChemStation run folder ({error}).") from error
    detectors = []
    for item in folder.datafiles:
        data = np.asarray(item.data)
        if data.ndim != 2 or not len(item.xlabels):
            continue
        kind = item.detector if item.detector in ("UV", "MS") else "other"
        labels = np.asarray(item.ylabels, dtype=float) if kind != "other" else np.arange(data.shape[1], dtype=float)
        detectors.append({"name": item.name, "kind": kind, "time_min": np.asarray(item.xlabels, dtype=float), "labels": labels,
                          "data": data, "unit": item.metadata.get("unit"), "mode": item.metadata.get("acquisition_mode")})
    if not detectors:
        raise BridgeError(f"{path.name} holds no detector signal this app reads (.uv, .ms or .ch files).")
    return {"source": path.name, "detectors": detectors, "metadata": dict(folder.metadata)}
