"""Whether a compound is known: what PubChem holds for its structure, asked by InChIKey.

A listed structure's InChIKey (27 letters, a hash: a structure nobody registered cannot be recovered from it) is sent
to PubChem's public service; for a registered compound PubChem's own number then asks for its depositors and its NMR
entries. Nothing else is sent: no name, structure, sample or user. The answer is kept on this computer by key
(``folder``), so a compound is asked once and the app shows it offline afterwards.

An answer: ``{"cid", "papers", "patents", "vendors", "nmr", "asked_on"}``. ``cid`` is None for a structure PubChem does
not hold; ``papers`` and ``patents`` are PubChem's counts of literature and patent references; ``vendors`` the
substance records of chemical vendors (a listing, also of make-on-demand catalogs: not stock); ``nmr`` the nuclei
with a 1D NMR entry on the record (SpectraBase, NMRShiftDB, HSDB, HMDB). A compound characterized only in a paper's
supporting information has no entry: PubChem cannot say that a paper reports its peaks.

Nothing here is evidence that a compound is in the tube, and no result word reads it.
"""
from __future__ import annotations

from datetime import date
import json
from pathlib import Path
import time
import urllib.error
import urllib.parse
import urllib.request

SERVICE = "https://pubchem.ncbi.nlm.nih.gov/rest/"
PAGE = "https://pubchem.ncbi.nlm.nih.gov/compound/{}"
PAUSE_S = .25        # between requests: PubChem asks for at most five a second
ASK_AGAIN_DAYS = 90  # an answer older than this is asked again (a compound may have been registered since)
NUCLEI = {"1H NMR Spectra": "1H", "13C NMR Spectra": "13C", "19F NMR Spectra": "19F", "31P NMR Spectra": "31P"}


def fetch(path: str, timeout: float = 10.) -> dict | None:
    """The JSON PubChem gives for one request; {} for "not found"; None when the service could not be reached."""
    request = urllib.request.Request(SERVICE + path, headers={"User-Agent": "Shift Happens"})
    try:
        with urllib.request.urlopen(request, timeout=timeout) as reply:
            return json.load(reply)
    except urllib.error.HTTPError as error:
        return {} if error.code in (400, 404) else None
    except (OSError, ValueError):
        return None


def _entries(record: dict, found: set) -> set:
    for section in record.get("Section", []):
        if section.get("TOCHeading") in NUCLEI and section.get("Information"):
            found.add(NUCLEI[section["TOCHeading"]])
        _entries(section, found)
    return found


def look_up(key: str, pause: float = PAUSE_S) -> dict | None:
    """Ask PubChem about one InChIKey: the answer, or None when a request failed (nothing is kept then)."""
    counts = fetch(f"pug/compound/inchikey/{urllib.parse.quote(key)}/property/PatentCount,LiteratureCount/JSON")
    if counts is None:
        return None
    rows = counts.get("PropertyTable", {}).get("Properties", [])
    answer = {"cid": None, "papers": 0, "patents": 0, "vendors": 0, "nmr": [], "asked_on": date.today().isoformat()}
    if not rows:
        return answer
    answer.update(cid=int(rows[0]["CID"]), papers=max(int(row.get("LiteratureCount") or 0) for row in rows),
                  patents=max(int(row.get("PatentCount") or 0) for row in rows))
    time.sleep(pause)
    sources = fetch(f"pug/compound/cid/{answer['cid']}/xrefs/SourceCategory/JSON")
    time.sleep(pause)
    spectra = fetch(f"pug_view/data/compound/{answer['cid']}/JSON?heading=1D+NMR+Spectra")
    if sources is None or spectra is None:
        return None
    # one row for the compound, its depositors' categories listed once per substance record
    answer["vendors"] = sum((row.get("SourceCategory") or []).count("Chemical Vendors")
                            for row in sources.get("InformationList", {}).get("Information", []))
    answer["nmr"] = sorted(_entries(spectra.get("Record", {}), set()), key=list(NUCLEI.values()).index)
    return answer


def folder() -> Path:
    """Where the answers are kept on this computer, a file per InChIKey: inside the library of measured compounds."""
    from . import measured_library
    return measured_library.folder() / "known"


def cached(key: str) -> dict | None:
    """The answer kept for this key, None without one or when it is older than ``ASK_AGAIN_DAYS``."""
    try:
        answer = json.loads((folder() / f"{key}.json").read_text(encoding="utf-8"))
        age = (date.today() - date.fromisoformat(answer["asked_on"])).days
    except (OSError, ValueError, KeyError, TypeError):
        return None
    return answer if 0 <= age <= ASK_AGAIN_DAYS else None


def keep(key: str, answer: dict) -> None:
    folder().mkdir(parents=True, exist_ok=True)
    (folder() / f"{key}.json").write_text(json.dumps(answer), encoding="utf-8")


def is_known(answer: dict) -> bool:
    """Whether a compound gets the "known" symbol on its row, from PubChem's answer for it (the dict described at the
    top of this file; a structure PubChem was not asked about yet never reaches here).

    answer["cid"] is None when PubChem does not hold the structure; answer["papers"], answer["patents"] and
    answer["vendors"] are counts; answer["nmr"] lists the nuclei with a spectrum on file, [] for none.
    """
    # A paper or a patent is asked for. A structure PubChem holds without either is often a catalog entry
    # nobody has made (27 of the 229 registered compounds in one run over a set of real reactions), so being registered is not enough.
    return bool(answer.get("papers") or answer.get("patents"))


def summary(answer: dict | None) -> str:
    """What PubChem holds for a compound, in a line: "1,065 papers, 17,085 patents · sold by 114 vendor listings ·
    ¹H and ¹³C spectra on file"; "" before it was asked."""
    if answer is None:
        return ""
    if answer.get("cid") is None:
        return "Not in PubChem (it may still be in SciFinder or Reaxys)"
    counted = [f"{answer[key]:,} {word if answer[key] != 1 else word[:-1]}" for key, word in (("papers", "papers"), ("patents", "patents")) if answer.get(key)]
    said = [", ".join(counted) if counted else "no paper or patent linked"]
    if answer.get("vendors"):
        said.append(f"listed by vendors ({answer['vendors']:,} listing{'s' if answer['vendors'] != 1 else ''})")
    if answer.get("nmr"):
        raised = {"1H": "¹H", "13C": "¹³C", "19F": "¹⁹F", "31P": "³¹P"}
        nuclei = [raised[nucleus] for nucleus in answer["nmr"]]
        said.append((" and ".join([", ".join(nuclei[:-1]), nuclei[-1]]) if len(nuclei) > 1 else nuclei[0])
                    + (" spectra" if len(nuclei) > 1 else " spectrum") + " on file")
    return "In PubChem: " + " · ".join(said)
