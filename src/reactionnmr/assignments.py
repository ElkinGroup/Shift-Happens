"""Which atoms of a structure give which signal of a spectrum.

Two kinds of record meet here. A chemist's assignment is stored (kind ``assignment``), one spectrum each, and only
the chemist changes or removes it. The app's assignments are the matches of the current screen, read when asked for
and never stored, so they always belong to the analysis on screen. For a set of atoms the chemist has assigned in a
spectrum, the app's match for the same atoms is left out. Once a Quick or Full analysis has judged a timepoint, its
assignments (``from_analysis``) stand in place of the app's there (``led``); the app's matches only give a mark its
atom where the analysis numbered none (``numbered``).

Atoms are places in the drawing's molblock, counted from 0. In a ¹H spectrum an atom stands for the hydrogens it
carries, so the methyl signal is assigned to the methyl carbon.

An assignment changes no result of the analysis; the amounts' integration windows sit where it puts its atoms
(``tubes._follow_assignments``).
"""
from __future__ import annotations

import math

from .models import timestamp
from .processed_spectra import current_processing, effective_experiment

KIND = "assignment"
NUCLEUS = {"1H": "¹H", "13C": "¹³C", "19F": "¹⁹F", "31P": "³¹P", "15N": "¹⁵N", "11B": "¹¹B"}
SAME_PEAK_PPM = {"1H": 0.02, "13C": 0.2}   # two positions closer than this are one peak; other nuclei: 0.2


def drawn_atoms(molecule, atom_ids) -> list[int]:
    """Places in the drawing, counted from 0, for places, atom ids ("atom-3"), or a prediction's hydrogen ids (a
    hydrogen becomes the atom it sits on)."""
    ids = molecule["atom_ids"]
    found = set()
    for value in atom_ids:
        if isinstance(value, str) and value.split(":")[0] in ids:
            value = ids.index(value.split(":")[0])
        if isinstance(value, bool) or not isinstance(value, int) or not 0 <= value < len(ids):
            raise ValueError("That atom is not part of this structure.")
        found.add(value)
    return sorted(found)


def atom_names(molecule, atom_ids) -> list[str]:
    """Element and place in the drawing, counted from 1: "C3"."""
    from rdkit import Chem
    mol = Chem.MolFromMolBlock(molecule["molblock"], removeHs=False)
    return [f"{mol.GetAtomWithIdx(index).GetSymbol()}{index + 1}" for index in drawn_atoms(molecule, atom_ids)]


def assignable(molecule, isotopes) -> list[int]:
    """Indices of the drawing's atoms that can give a signal in a spectrum of these nuclei."""
    from rdkit import Chem
    mol = Chem.MolFromMolBlock(molecule["molblock"], removeHs=False)
    elements = {isotope.lstrip("0123456789") for isotope in isotopes}
    return [atom.GetIdx() for atom in mol.GetAtoms()
            if atom.GetSymbol() in elements or "H" in elements and atom.GetTotalNumHs(includeNeighbors=True)]


def _position(value, low, high, name):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError("Pick a peak or a region in the spectrum first.")
    if not low - 1e-9 <= value <= high + 1e-9:
        raise ValueError(f"{value:g} ppm is outside the {name} range of this spectrum.")
    return float(value)


def _offsets(store, experiment):
    processing = current_processing(store, experiment["id"]) or {}
    return [float(processing.get("alignment_ppm") or 0), float(processing.get("carbon_alignment_ppm") or 0)]


def assign(store, experiment_id, peak, candidate_id, atom_ids, by="chemist") -> dict:
    """Store the chemist's assignment of atoms to a peak and return it as ``listing`` gives it.

    ``peak``: NMR ``{"ppm", "ppm2" or None}``, with ``"range": [low, high]`` (and ``"range2"`` on a map) when a
    region was dragged; LC-MS
    ``{"minutes", "mz" or None}``, which takes the whole compound and no atoms. Assigning the same atoms again in
    the same spectrum moves the assignment.
    """
    if by != "chemist":
        raise ValueError("The app's assignments are read from the analysis and are not stored.")
    candidate = store.get("candidate", candidate_id)
    molecule = store.get("molecule", candidate["molecule_id"])
    value = {"experiment_id": experiment_id, "candidate_id": candidate_id, "by": "chemist", "updated_at": timestamp()}
    if "minutes" in peak:
        minutes, mz = peak["minutes"], peak.get("mz")
        if any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or v < 0
               for v in (minutes, 0 if mz is None else mz)):
            raise ValueError("Pick a peak in the chromatogram first.")
        value.update(atom_ids=[], peak={"minutes": float(minutes), "mz": None if mz is None else float(mz)})
    else:
        experiment = store.get("experiment", experiment_id)
        shown = effective_experiment(store, experiment)
        atoms = drawn_atoms(molecule, atom_ids)
        if not atoms:
            raise ValueError("Pick the atoms on the structure first.")
        allowed = set(assignable(molecule, experiment["isotopes"]))
        wrong = [name for name, index in zip(atom_names(molecule, atoms), atoms) if index not in allowed]
        if wrong:
            nuclei = "–".join(NUCLEUS.get(isotope, isotope) for isotope in experiment["isotopes"])
            raise ValueError(f"{', '.join(wrong)} cannot give a signal in a {nuclei} spectrum.")
        offsets = _offsets(store, experiment)
        windows = [axis["window"] for axis in shown["axes"]]
        position = [_position(peak.get("ppm"), *windows[0], NUCLEUS.get(experiment["isotopes"][0], "ppm"))]
        if experiment.get("dimension") == 2:
            position.append(_position(peak.get("ppm2"), *windows[1], NUCLEUS.get(experiment["isotopes"][1], "ppm")))
        acquired = {"positions_ppm": [p - offset for p, offset in zip(position, offsets)]}
        for axis, key in enumerate(("range", "range2")[:len(position)]):   # the edges of a dragged region
            if peak.get(key):
                edges = sorted(_position(edge, *windows[axis], NUCLEUS.get(experiment["isotopes"][axis], "ppm")) for edge in peak[key])
                acquired[key] = [edge - offsets[axis] for edge in edges]
        value.update(atom_ids=atoms, acquired=acquired, source_data_hash=experiment["data_hash"])
    with store.transaction():
        for previous in store.list(KIND, experiment_id=experiment_id, candidate_id=candidate_id):
            if previous["atom_ids"] == value["atom_ids"] and ("peak" not in value or previous.get("peak") == value["peak"]):
                value.update(id=previous["id"], created_at=previous["created_at"])
        value.setdefault("created_at", value["updated_at"])
        saved = store.put(KIND, value)
    return _shown(store, saved)


def unassign(store, assignment_id) -> None:
    """Remove a chemist's assignment. The app's own are not stored and go when the analysis changes."""
    store.delete(KIND, assignment_id)


def _shown(store, record) -> dict:
    """A stored record as widgets read it: the peak in the spectrum's current referencing, atoms also as indices."""
    value = {"id": record["id"], "experiment_id": record["experiment_id"], "candidate_id": record["candidate_id"],
             "atom_ids": record["atom_ids"], "by": "chemist", "stale": False}
    if "peak" in record:
        return dict(value, peak=record["peak"])
    experiment = store.get("experiment", record["experiment_id"])
    offsets = _offsets(store, experiment)
    position = [p + offset for p, offset in zip(record["acquired"]["positions_ppm"], offsets)]
    peak = {"ppm": position[0], "ppm2": position[1] if len(position) == 2 else None}
    for axis, key in enumerate(("range", "range2")):
        if key in record["acquired"]:
            peak[key] = [edge + offsets[axis] for edge in record["acquired"][key]]
    return dict(value, peak=peak, isotopes=experiment["isotopes"],
                stale=record["source_data_hash"] != experiment["data_hash"])


def current_screen(store):
    from . import screening_workflow
    return screening_workflow.current_screen(store, screening_workflow.screen_key(store))


def from_screen(store, screen) -> list[dict]:
    """The app's assignments: each predicted signal or cross-peak the screen matched to a measured one."""
    molecules = {c["id"]: store.get("molecule", c["molecule_id"]) for c in store.list("candidate")}
    isotopes = {e["id"]: e["isotopes"] for e in store.list("experiment")}
    found = []
    for row in (screen or {}).get("results", []):
        molecule = molecules.get(row["candidate_id"])
        if molecule is None:
            continue
        matches = [(match, [match["observed_ppm"], None], match["atom_ids"], match.get("predicted_ppm"))
                   for match in row.get("matches", [])]
        matches += [(match, match["observed_positions"], [atom for pair in match["atom_pairs"] for atom in pair],
                     match.get("positions"))
                    for channel in row.get("correlation_support", []) for match in channel.get("matches", [])]
        for match, position, atom_ids, predicted in matches:
            try:
                atoms = drawn_atoms(molecule, atom_ids)
            except ValueError:   # a prediction made for another drawing of the compound
                continue
            found.append({"id": f"app:{row['candidate_id']}:{match['observed_peak_id']}:{atoms[0]}",
                          "experiment_id": match["experiment_id"], "candidate_id": row["candidate_id"],
                          "peak": {"ppm": float(position[0]), "ppm2": None if position[1] is None else float(position[1])},
                          "atom_ids": atoms, "by": "app", "stale": False,
                          "isotopes": isotopes.get(match["experiment_id"], []), "predicted": predicted})
    return found


def listing(store, experiment_id=None, candidate_id=None, screen=None) -> list[dict]:
    """Every assignment: ``{id, experiment_id, peak, candidate_id, atom_ids, by, stale, isotopes}``.

    ``atom_ids`` are places in the structure's molblock, counted from 0; ``by`` is "chemist" or "app"; ``stale``
    says the spectrum's data changed after the chemist assigned it. ``screen``: the screen record whose matches are
    the app's assignments (default: the current one; ``{}`` for none).
    """
    chemist = [_shown(store, record) for record in store.list(KIND)]
    taken = {(a["experiment_id"], a["candidate_id"], tuple(a["atom_ids"])) for a in chemist}
    app = [a for a in from_screen(store, screen if screen is not None else current_screen(store))
           if (a["experiment_id"], a["candidate_id"], tuple(a["atom_ids"])) not in taken]
    return [a for a in chemist + app
            if experiment_id in (None, a["experiment_id"]) and candidate_id in (None, a["candidate_id"])]


ANALYSIS = "analysis"   # ``by`` of an assignment a Quick or Full analysis made: a signal, with no atoms numbered
ANALYSIS_NUCLEI = ("1H", "13C", "19F", "31P")   # the 1D spectra an analysis's stated shifts are placed on
ANALYSIS_RUNS = ("LC-MS", "GC-MS", "MS", "UV", "HPLC", "GC")   # what an analysis calls a chromatogram's peak ("4.31 min, ...")
NUMBER_PPM = {"1H": .05, "13C": 1.}   # an unnumbered mark takes the atoms of the app's match this close to it; other nuclei: 1.
ON_PPM = {"1H": .02, "13C": 1.}   # a cross-peak's coordinate this close to a shift an analysis gave a compound lies on it; other nuclei: 1.


def multiplet_ranges(store, experiment_id, sample_id) -> list[tuple[float, float]]:
    """``(low, high)`` of each 1H multiplet of a spectrum: the typed signal table's items (what the analyses read),
    and the fitted multiplets. A spectrum with neither gives none."""
    from . import signal_table
    from .experimental_splitting import current_result
    table = signal_table.table(store, sample_id) if sample_id else None
    found = [tuple(sorted(item["range_ppm"])) for spectrum in (table or {}).get("spectra") or []
             if spectrum["experiment_id"] == experiment_id for item in spectrum["items"] if item.get("range_ppm")]
    found += [tuple(sorted(row["range_ppm"])) for row in (current_result(store, experiment_id) or {}).get("bundle", {}).get("multiplets", [])]
    return found


def _numbered(molecule, smiles, numbers, isotopes) -> list[int]:
    """Places in the drawing for atoms an analysis numbered in its own SMILES (``numbers`` from 1, in RDKit's order of
    ``smiles``): the two are laid on each other atom by atom. [] when they are not one structure, a number is outside
    it, or an atom cannot give a signal in a spectrum of these nuclei: the assignment then keeps its words alone."""
    from rdkit import Chem
    written, drawn = Chem.MolFromSmiles(smiles or ""), Chem.MolFromMolBlock(molecule["molblock"], removeHs=False)
    if written is None or drawn is None or written.GetNumHeavyAtoms() != drawn.GetNumHeavyAtoms():
        return []
    match = drawn.GetSubstructMatch(written)
    if len(match) != written.GetNumAtoms() or any(not 1 <= number <= len(match) for number in numbers):
        return []
    atoms, allowed = sorted({match[number - 1] for number in numbers}), set(assignable(molecule, isotopes))
    return atoms if atoms and all(atom in allowed for atom in atoms) else []


def labelled(store) -> dict[str, dict]:
    """``{"S3": spectrum}``: the labels the analyses know the spectra by. A saved Full analysis keeps its own
    (``spectra``); one saved before that, and a Quick analysis, are counted as ``consult.packet`` counts them: every
    spectrum the app picks peaks in, in the store's order, a reference tube's last."""
    from . import detailed
    from .tubes import REFERENCE_ROLE
    spectra = {item["id"]: item for item in store.list("experiment")}
    kept = (detailed.latest(store) or {}).get("spectra")
    if kept:
        return {label: spectra[identifier] for label, identifier in kept.items() if identifier in spectra}
    own = (store.list("analysis") or [{}])[-1].get("sample_id")
    aside = {record["sample_id"] for record in store.list("tube") if record.get("role") == REFERENCE_ROLE}
    picked = [item for item in spectra.values() if item.get("role") == "target" and (
        item.get("dimension") == 2 or item.get("dimension") == 1 and item["isotopes"][0] in ANALYSIS_NUCLEI)]
    return {f"S{number}": item for number, item in enumerate(sorted(picked, key=lambda item: item.get("sample_id", own) in aside), 1)}


MAPS = ("HSQC", "HMQC", "HMBC", "H2BC", "COSY", "TOCSY", "NOESY", "ROESY", "HETCOR", "HOESY", "INADEQUATE")
SPOKEN = {"PROTON": "1H", "CARBON": "13C", "DEPT": "13C", "APT": "13C", "FLUORINE": "19F", "PHOSPHORUS": "31P"}


def _technique(text) -> str:
    """What a line of an analysis's evidence was measured in, however the analysis wrote it: a 2D map's kind ("1H-13C
    HSQC (S3)": "HSQC"), "LC-MS" for any chromatogram ("LCMS", "LC/MS (ESI+)", "HPLC"), else the nucleus ("1H NMR",
    "¹H", "13C{1H}", "proton": "1H"), else the words as written. Only "1H", "13C" and "LC-MS" to the letter were
    read: a reply that said "1H NMR" drew none of its marks, and the app's own were already gone."""
    import re
    import unicodedata
    said = unicodedata.normalize("NFKC", str(text or "")).strip()
    upper = said.upper()
    for kind in MAPS:
        if kind in upper:
            return kind
    if re.search(r"\b(?:U?H?PLC|LC|GC|SFC|UV|DAD|TIC|E?LSD|MS)\b|CHROMATOGRA|LCMS|GCMS", upper):
        return upper if upper in ANALYSIS_RUNS else "LC-MS"
    places = {nucleus: found.start() for nucleus in ANALYSIS_NUCLEI
              if (found := re.search(rf"(?<![0-9]){nucleus}(?![0-9a-z])", said))}
    if places:
        return min(places, key=places.get)
    return next((nucleus for word, nucleus in SPOKEN.items() if word in upper), said)


def _shift(text) -> tuple[float, float] | None:
    """``analysis_report._span`` of a shift as an analysis wrote it, also behind "δ", "ca.", "about" or "~" and with
    a typeset minus; None for words that state no shift ("not seen as its own line", "expected 7.27, under CHCl3")."""
    import re
    import unicodedata

    from .analysis_report import _span
    said = unicodedata.normalize("NFKC", str(text or "")).replace("\u2212", "-")
    return _span(re.sub(r"^\s*(?:(?:\u03b4|delta|ca\.?|about|approximately|approx\.?|at|~|\u2248)\s*[:=]?\s*)+", "", said, flags=re.I))


def _minutes(text) -> float | None:
    """The retention time a line states: "4.31 min", "RT 4.31", "tR = 4.31", or the time alone before anything else
    ("4.31, m/z 330.2"); None for a line that gives only a mass."""
    import re
    said = str(text or "")
    found = (re.search(r"(\d+(?:\.\d+)?)\s*min", said)
             or re.search(r"(?:\bRT|\bt\s*R|retention(?:\s+time)?)\s*(?:of|at|=|:)?\s*(\d+(?:\.\d+)?)", said, re.I)
             or re.match(r"\s*(\d{1,2}\.\d+)\s*(?:$|[,;(])", said))
    return float(found.group(1)) if found else None


def _coordinates(text) -> list[float]:
    """The two coordinates of a cross-peak as written ("3.81, 52.1"; "1H 3.81 / 13C 52.1": the nuclei's own numbers
    are no coordinates)."""
    import re
    import unicodedata
    said = unicodedata.normalize("NFKC", str(text or "")).replace("\u2212", "-")
    said = re.sub(r"(?<![0-9.])\d{1,2}[A-Z][a-z]?\b", " ", said)
    return [float(number) for number in re.findall(r"-?\d+(?:\.\d+)?", said)[:2]]


def _named(text, labels) -> list[str]:
    """The spectra a line of evidence names, as written ("S1; same in S6-S10": S1, S6, S7 ... S10), of ``labels``."""
    import re
    found = [f"S{number}" for first, last in re.findall(r"\bS(\d+)(?:\s*(?:-|to|\u2013)\s*S?(\d+))?", str(text or ""))
             for number in range(int(first), int(last or first) + 1)]
    return [label for label in dict.fromkeys(found) if label in labels]


def analyzed(store) -> tuple[str | None, list[dict]]:
    """(the timepoint the analyses judge, its spectra): the analysis's own sample (``detailed.reading`` is shown for
    it). Where that holds no spectrum (a clean reference uploaded alone is filed as a timepoint of its own), the
    timepoint of the first spectrum, which the analyses read as "T1" (``workspace._places``): otherwise a multi-timepoint
    reaction has a right Full analysis and none of it drawn, the app's matches in its place."""
    sample, spectra = (store.list("analysis") or [{}])[-1].get("sample_id"), store.list("experiment")
    if not any(item.get("sample_id", sample) == sample for item in spectra):
        sample = next((item.get("sample_id", sample) for item in labelled(store).values()), sample)
    return sample, [item for item in spectra if item.get("sample_id", sample) == sample]


def from_analysis(store, screen=None) -> list[dict]:
    """What a Quick or Full analysis said of the analyzed timepoint's signals, as assignments (``by`` ``ANALYSIS``):
    ``peak`` holds ``ppm`` and, for a 1H signal, the ``range`` of its whole multiplet; ``atom_ids`` is empty (the
    analyses name atoms in words: ``said``); ``source`` is "Full analysis" or "Quick analysis".

    The Full analysis: each shift a recorded compound's evidence states (``detailed.reading`` says which listed
    compounds it is), on the 1D spectra of that nucleus its line names ("S1; same in S6-S10", ``labelled``), else the
    timepoint's first: a wetter tube's OH doublets drawn on the dry one's spectrum sat where it has no signal. A range
    as written is the signal; one shift takes the multiplet that holds it (``multiplet_ranges``). The Quick analysis, where no Full analysis is saved: the
    signals its reply gave a listed compound (``consult.credit``). The app's own matches,
    drawn after an analysis, got easy assignments wrong.

    The analyses record no cross-peaks, so a 2D map's are placed from their 1D shifts (so that the analysis assigns
    the 2D maps and all other spectra as well): a cross-peak the timepoint's comparison picked
    (``screen``: its scans; none without it) is a compound's when each coordinate lies on a shift the analysis gave
    that compound (``ON_PPM``; a 1H coordinate anywhere in its signal's range). A one-bond map (HSQC) of a compound
    with no shift recorded on the other nucleus is placed by 1H alone, where it has such an atom (water has no carbon:
    the noise ridge at its 1H shift and a sugar CH2 under it were drawn as water's); a long-range one (HMBC) needs both, and a
    1H-1H map two different signals.

    Compounds the Full analysis could not tell apart and measured together (a ``set`` of its report) have their
    evidence and their signals of the ledger recorded on the set, not on its members: each listed member takes them.

    A Full analysis assigns every spectrum in full (``detailed.ASSIGN_METHOD``, ``MAPS_METHOD``): it records the cross-peaks
    itself ("HSQC", "3.81, 52.1") and numbers the atoms: such a cross-peak is drawn where it was recorded, on the picked
    cross-peak there if one is, and its map gets none placed from the 1D shifts for that compound. Of several maps of
    one kind it goes on the first its line names (else the timepoint's first) and on each other named one that has a
    picked cross-peak there ("S4; also S3, S5", but not where it is "aliased to 80.2 in S5"); ``atom_ids`` are then
    the drawing's atoms (``_numbered``), and the assignment can be kept as the chemist's own.

    A peak of the timepoint's LC-MS run that an analysis gave a compound ("4.31 min, ...")
    has ``peak`` ``{"minutes", "mz"}``, as the chemist's own assignment of a peak has.

    A shift on a nucleus the timepoint has no 1D spectrum of ("13C", "133.0 (HSQC f1)") is drawn on no 1D spectrum and
    still places the maps' cross-peaks: an HMBC of a crude with no 13C spectrum had none of its 69 marked, each needing
    a carbon shift. A cross-peak placed from the 1D shifts carries the atoms those assignments numbered.
    The lines are read as written (``_technique``, ``_shift``, ``_minutes``, ``_coordinates``)."""
    from . import consult, detailed, knowns

    sample, spectra = analyzed(store)
    found, seen, recorded = [], set(), set()   # recorded: (map, compound) whose cross-peaks the analysis wrote itself
    stated = []   # (compound, nucleus, low, high, said, source, atoms): shifts on a nucleus with no 1D spectrum here
    scans = {scan.get("experiment_id"): scan for scan in (screen or {}).get("scans", [])}
    molecules = {item["id"]: item["molecule_id"] for item in store.list("candidate")}

    def atoms_of(candidate_id, entry, experiment):
        if not entry.get("atom_numbers") or candidate_id not in molecules:
            return []
        return _numbered(store.get("molecule", molecules[candidate_id]), entry.get("atoms_in"), entry["atom_numbers"], experiment["isotopes"])

    def add(experiment, candidate_id, ppm, span, said, source, ppm2=None, run=None, atoms=()):
        key = (experiment["id"], candidate_id, round(ppm, 3), None if ppm2 is None else round(ppm2, 2))
        if key in seen:
            return
        seen.add(key)
        peak = dict(run) if run else {"ppm": float(ppm), "ppm2": None if ppm2 is None else float(ppm2)}
        if span:
            peak["range"] = [float(span[0]), float(span[1])]
        found.append({"id": f"analysis:{candidate_id}:{experiment['id']}:{key[2]}:{key[3]}", "experiment_id": experiment["id"],
                      "candidate_id": candidate_id, "peak": peak, "atom_ids": list(atoms), "by": ANALYSIS, "stale": False,
                      "isotopes": experiment.get("isotopes") or [], "said": said, "source": source})

    def maps():
        """The 2D maps' cross-peaks, from the 1D assignments found so far."""
        given, holds = {}, {}   # candidate -> nucleus -> [(low, high, said, source, atoms)]; (candidate, nucleus) -> it has such an atom
        for item in [item for item in found if item["peak"].get("ppm2", 0) is None]:
            nucleus, peak = item["isotopes"][0], item["peak"]
            low, high = peak.get("range") or [peak["ppm"]] * 2
            reach = ON_PPM.get(nucleus, 1.)
            given.setdefault(item["candidate_id"], {}).setdefault(nucleus, []).append(
                (low - reach, high + reach, item["said"], item["source"], tuple(item["atom_ids"])))
        for candidate_id, nucleus, low, high, said, source, atoms in stated:
            reach = ON_PPM.get(nucleus, 1.)
            given.setdefault(candidate_id, {}).setdefault(nucleus, []).append((low - reach, high + reach, said, source, tuple(atoms)))
        for experiment in spectra:
            if experiment.get("dimension") != 2 or experiment["id"] not in scans:
                continue
            axes, one_bond = experiment["isotopes"], knowns._kind(experiment) == "HSQC"
            for _, position, _ in knowns._peaks(scans[experiment["id"]]):
                if len(position) != 2 or axes == ["1H", "1H"] and abs(position[0] - position[1]) <= 2 * ON_PPM["1H"]:
                    continue   # the diagonal of a 1H-1H map is no correlation
                for candidate_id, shifts in given.items():
                    if (experiment["id"], candidate_id) in recorded:
                        continue
                    hits = [next((span for span in shifts.get(nucleus, ()) if span[0] <= value <= span[1]), None)
                            for nucleus, value in zip(axes, position)]
                    for nucleus in axes:
                        if (candidate_id, nucleus) not in holds:
                            holds[candidate_id, nucleus] = candidate_id not in molecules or bool(
                                assignable(store.get("molecule", molecules[candidate_id]), [nucleus]))
                    lone = one_bond and all(hit or (nucleus != "1H" and nucleus not in shifts and holds[candidate_id, nucleus])
                                            for hit, nucleus in zip(hits, axes))
                    if (all(hits) and (axes != ["1H", "1H"] or hits[0] != hits[1])) or lone:
                        first = next(hit for hit in hits if hit)
                        add(experiment, candidate_id, position[0], None, first[2], first[3], position[1],
                            atoms=sorted({atom for hit in hits if hit for atom in hit[4]}))

    told = detailed.reading(store)
    if told is not None:
        report = (detailed.latest(store) or {}).get("report") or {}
        first = {nucleus: next((item for item in spectra if item.get("dimension") == 1 and item["isotopes"] == [nucleus]), None)
                 for nucleus in ANALYSIS_NUCLEI}
        chromatogram = next((item for item in spectra if item.get("kind") == "LC-MS"), None)
        ranges = multiplet_ranges(store, first["1H"]["id"], sample) if first["1H"] else []
        labels, held = labelled(store), {first["1H"]["id"]: ranges} if first["1H"] else {}

        judged = {item["id"] for item in spectra}

        def spectra_of(entry, kind, dimension):
            """The timepoint's spectra of one kind that a line of evidence names."""
            return [item for item in (labels[label] for label in _named(entry.get("shows"), labels)) if item["id"] in judged
                    and item.get("dimension") == dimension and kind in (item["isotopes"] if dimension == 1 else
                    (str(item.get("kind") or "").upper(), str(knowns._kind(item) or "").upper()))]
        def rows_of(recorded):
            """The listed compounds a recorded compound is, or the listed members of a recorded set."""
            if "members" in recorded:
                return [identifier for identifier, entry in told["by"].items() if recorded.get("name") and entry["set_name"] == recorded["name"]]
            return [identifier for identifier, entry in told["by"].items() if entry["key"] == recorded["smiles"]]

        reported = (report.get("compounds") or []) + (report.get("sets") or [])
        for compound in reported:
            ids = rows_of(compound)
            for entry in compound.get("evidence") or []:
                nucleus, span = _technique(entry.get("technique")), _shift(entry.get("observed"))
                minutes = _minutes(entry.get("observed")) if nucleus in ANALYSIS_RUNS else None
                if minutes is not None and chromatogram is not None:
                    for identifier in ids:
                        add(chromatogram, identifier, minutes, None, str(entry.get("shows") or "").strip(), "Full analysis",
                            run={"minutes": minutes, "mz": None})
                    continue
                chart = next((item for item in spectra if item.get("dimension") == 2 and nucleus.upper() in
                              (str(item.get("kind") or "").upper(), str(knowns._kind(item) or "").upper())), None)
                if chart is not None:   # a cross-peak it recorded: "3.81, 52.1", the 1H coordinate first
                    values = _coordinates(entry.get("observed"))
                    if len(values) < 2:
                        continue
                    charts = spectra_of(entry, nucleus.upper(), 2) or [chart]
                    for chart in charts:
                        axes = chart["isotopes"]
                        place = values if axes[0] == axes[1] or axes[0] == "1H" else values[::-1]
                        near = [position for _, position, _ in knowns._peaks(scans[chart["id"]]) if len(position) == 2 and all(
                            abs(at - value) <= ON_PPM.get(axis, 1.) for at, value, axis in zip(position, place, axes))] if chart["id"] in scans else []
                        if not near and chart is not charts[0]:
                            continue
                        place = min(near, key=lambda position: sum(abs(at - value) / ON_PPM.get(axis, 1.) for at, value, axis in zip(position, place, axes)),
                                    default=place)
                        for identifier in ids:
                            recorded.add((chart["id"], identifier))
                            add(chart, identifier, place[0], None, str(entry.get("shows") or "").strip(), "Full analysis", place[1],
                                atoms=atoms_of(identifier, entry, chart))
                    continue
                if span is None:
                    continue
                if first.get(nucleus) is None:   # no 1D spectrum of it here: the shift still places the maps' cross-peaks
                    if nucleus in NUCLEUS:
                        for identifier in ids:
                            stated.append((identifier, nucleus, *span, str(entry.get("shows") or "").strip(), "Full analysis",
                                           atoms_of(identifier, entry, {"isotopes": [nucleus]})))
                    continue
                low, high = span
                for experiment in spectra_of(entry, nucleus, 1) or [first[nucleus]]:
                    within = None if nucleus != "1H" else span
                    if nucleus == "1H" and high == low:   # one shift: the narrowest multiplet that holds it, else one that ends this close to it
                        if experiment["id"] not in held:
                            held[experiment["id"]] = multiplet_ranges(store, experiment["id"], sample)
                        within = min((one for one in held[experiment["id"]] if one[0] - SAME_PEAK_PPM["1H"] <= low <= one[1] + SAME_PEAK_PPM["1H"]),
                                     key=lambda one: (not one[0] <= low <= one[1], one[1] - one[0]), default=None)
                    for identifier in ids:
                        add(experiment, identifier, (low + high) / 2, within, str(entry.get("shows") or "").strip(), "Full analysis",
                            atoms=atoms_of(identifier, entry, experiment))
        # its ledger of every 1H signal: one it gave a reported compound and wrote no evidence line for (4 of 91 rows
        # of a virtual crude) is that compound's too
        named = {compound.get("name"): rows_of(compound) for compound in reported}
        for row in report.get("ledger") or [] if first["1H"] else []:
            ppm = row.get("ppm")
            if row.get("state") != "explained" or not named.get(row.get("by")) or not isinstance(ppm, (int, float)):
                continue
            span = min((held for held in ranges if held[0] <= ppm <= held[1]), key=lambda held: held[1] - held[0], default=None)
            for identifier in named[row["by"]]:
                if not any(item["candidate_id"] == identifier and item["experiment_id"] == first["1H"]["id"] and (
                        abs(item["peak"]["ppm"] - ppm) <= SAME_PEAK_PPM["1H"] or item["peak"].get("range") and
                        item["peak"]["range"][0] <= ppm <= item["peak"]["range"][1]) for item in found):
                    add(first["1H"], identifier, float(ppm), span, "", "Full analysis")
    else:
        by_id = {item["id"]: item for item in spectra}
        for item in consult._credited(store):
            place = item["place"]
            experiment = by_id.get(place.get("experiment_id"))
            if place["kind"] == "1H" and experiment is not None:
                add(experiment, item["candidate_id"], place["signal"]["ppm"], place.get("range"), item["likely"], "Quick analysis")
            elif place["kind"] == "ion" and experiment is not None:
                add(experiment, item["candidate_id"], place["signal"]["minutes"], None, item["likely"], "Quick analysis", run=place["signal"])
    maps()
    return found


def named_by_analysis(store) -> list[dict]:
    """The 1H signals a saved Full analysis's ledger gives to what is no reported compound (the solvent, a 13C
    satellite, an artifact, an unknown it named): ``[{experiment_id, ppm, text, kind}]`` on the analyzed timepoint's
    first 1H spectrum, ``kind`` "artifact" or "medium" as ``Session.signal_owners`` draws them; [] without one."""
    from . import consult, detailed
    report = (detailed.latest(store) or {}).get("report") or {}
    proton = next((item for item in analyzed(store)[1] if item.get("dimension") == 1 and item["isotopes"] == ["1H"]), None)
    compounds = {compound.get("name") for compound in report.get("compounds") or []}
    return [{"experiment_id": proton["id"], "ppm": float(row["ppm"]), "text": str(row["by"]),
             "kind": "artifact" if any(word in str(row["by"]).lower() for word in consult.NAMED_SIDE) else "medium"}
            for row in report.get("ledger") or [] if proton is not None and row.get("state") == "explained" and row.get("by")
            and row["by"] not in compounds and isinstance(row.get("ppm"), (int, float))]


def numbered(theirs: list[dict], apps: list[dict]) -> list[dict]:
    """An analysis's assignments (``theirs``) with an atom on each mark that had none, from the app's matches on the
    same spectra (``apps``) (when a compound is found and it is selected, all peaks should be
    assigned with shapes and numbers on all the spectra).

    A mark that numbers no atom (a Quick analysis, and a Full analysis saved by an earlier version, name atoms in words; numbers
    may fit no atom of the drawing) takes the atoms of the app's match of that compound on that very peak, else of its
    nearest match within ``NUMBER_PPM`` whose atoms no mark has yet (the analysis put a methoxy at 3.72 where the app
    had matched it to the line at 3.70), and says so (``numbered_by`` "app"). Which signal is the compound's stays
    the analysis's call; only the atom is the app's, and no match of the app's is drawn as a mark of its own."""
    marks = [dict(item) for item in theirs]
    taken = {}   # (spectrum, compound) -> atoms on the analysis's marks
    for item in marks:
        taken.setdefault((item["experiment_id"], item["candidate_id"]), set()).update(item["atom_ids"])
    used = set()
    for item in marks:
        if item["atom_ids"] or "ppm" not in item["peak"]:
            continue
        key = (item["experiment_id"], item["candidate_id"])
        atoms = set()
        for row in apps:
            if (row["experiment_id"], row["candidate_id"]) == key and same_peak(row["peak"], item["peak"], item["isotopes"]) \
                    and not taken[key].intersection(row["atom_ids"]):
                atoms.update(row["atom_ids"])
                used.add(row["id"])
        if atoms:
            item["atom_ids"], item["numbered_by"] = sorted(atoms), "app"
            taken[key].update(atoms)
    apart = sorted(((abs(row["peak"]["ppm"] - item["peak"]["ppm"]), index, row) for index, item in enumerate(marks)
                    if not item["atom_ids"] and item["peak"].get("ppm") is not None and item["peak"].get("ppm2") is None
                    for row in apps if (row["experiment_id"], row["candidate_id"]) == (item["experiment_id"], item["candidate_id"])
                    and row["peak"].get("ppm2") is None), key=lambda found: found[:2])
    for distance, index, row in apart:   # nearest first, one match to one mark
        item, key = marks[index], (row["experiment_id"], row["candidate_id"])
        if (distance <= NUMBER_PPM.get((item["isotopes"] or [""])[0], 1.) and not item["atom_ids"] and row["id"] not in used
                and not taken[key].intersection(row["atom_ids"])):
            item["atom_ids"], item["numbered_by"] = sorted(row["atom_ids"]), "app"
            taken[key].update(row["atom_ids"])
            used.add(row["id"])
    return marks


def led(store, rows: list[dict], screen=None) -> list[dict]:
    """``rows`` (every spectrum's assignments) once a Quick or Full analysis has run: on the analyzed timepoint the
    analysis's assignments (``from_analysis``; ``screen``: that timepoint's comparison, for its 2D maps) stand in
    place of the app's, each with an atom (``numbered``). The app's matches there
    go, also where the analysis said nothing of a signal. The chemist's own, and other timepoints' spectra, which no
    analysis judged, are untouched."""
    judged = {item["id"] for item in analyzed(store)[1]}
    apps = [row for row in rows if row["by"] == "app" and row["experiment_id"] in judged]
    return [row for row in rows if row["by"] != "app" or row["experiment_id"] not in judged] + numbered(from_analysis(store, screen), apps)


def same_peak(first, second, isotopes=()) -> bool:
    """Whether two picked positions are one peak of a spectrum (a region holds every position inside it)."""
    if "minutes" in first or "minutes" in second:
        return ("minutes" in first and "minutes" in second and abs(first["minutes"] - second["minutes"]) <= 0.05
                and (first.get("mz") is None or second.get("mz") is None or abs(first["mz"] - second["mz"]) <= 0.5))
    for key, edges, isotope in zip(("ppm", "ppm2"), ("range", "range2"), list(isotopes) + ["", ""]):
        a, b = first.get(key), second.get(key)
        if (a is None) != (b is None):
            return False
        if a is None:
            continue
        tolerance = SAME_PEAK_PPM.get(isotope, 0.2)
        spans = [peak.get(edges) or [peak[key], peak[key]] for peak in (first, second)]
        if max(spans[0][0], spans[1][0]) - min(spans[0][1], spans[1][1]) > tolerance:
            return False
    return True


def peaks_of_atoms(records, candidate_id, atoms) -> list[dict]:
    """The assignments (from ``listing``) that hold any of these atom indices of a structure: the peaks to light up."""
    wanted = set(atoms)
    return [a for a in records if a["candidate_id"] == candidate_id and wanted.intersection(a["atom_ids"])]


def atoms_of_peak(records, experiment_id, peak) -> dict[str, list[int]]:
    """Atom indices per structure assigned to this peak of a spectrum: the atoms to light up."""
    found = {}
    for a in records:
        if a["experiment_id"] == experiment_id and same_peak(a["peak"], peak, a.get("isotopes", ())):
            found.setdefault(a["candidate_id"], [])
            found[a["candidate_id"]] += [index for index in a["atom_ids"] if index not in found[a["candidate_id"]]]
    return found


def peak_text(record) -> str:
    """"3.79 ppm (¹H)", "7.41 / 128.6 ppm", "6.2–6.5 ppm (¹H)", "4.31 min, m/z 163.1"."""
    peak = record["peak"]
    if "minutes" in peak:
        return f"{peak['minutes']:.2f} min" + ("" if peak.get("mz") is None else f", m/z {peak['mz']:.1f}")
    isotopes = record.get("isotopes") or ["1H"]
    places = [2 if isotope in ("1H", "19F", "31P") else 1 for isotope in isotopes]
    if peak.get("ppm2") is not None:
        return f"{peak['ppm']:.{places[0]}f} / {peak['ppm2']:.{places[-1]}f} ppm"
    nucleus = NUCLEUS.get(isotopes[0], isotopes[0])
    if peak.get("range"):
        low, high = peak["range"]
        return f"{low:.{places[0]}f}–{high:.{places[0]}f} ppm ({nucleus})"
    return f"{peak['ppm']:.{places[0]}f} ppm ({nucleus})"


def si_text(store, molblock: str, records) -> str:
    """A compound's assignments as a Supporting Information listing: "1H NMR (400 MHz, CDCl3) δ
    8.37 (d, J = 4.7 Hz, 1H), 7.30–7.21 (m, 2H); 13C NMR (101 MHz, CDCl3) δ 155.6, 128.4." Highest shift first. For
    each nucleus the 1D spectrum holding most of its assignments; a 1H signal is the measured multiplet its peak lies
    in (pattern and J from the spectrum's multiplets, a range for "m"), its hydrogens those the assigned atoms carry;
    13C only when assigned. ``records``: the compound's assignments (``listing``); "" when none is 1D 1H or 13C."""
    from collections import Counter

    from rdkit import Chem

    from .consult import _multiplets
    mol = Chem.MolFromMolBlock(molblock, removeHs=False)
    experiments = {experiment["id"]: experiment for experiment in store.list("experiment")}
    parts = []
    for isotope in ("1H", "13C"):
        mine = [record for record in records if list(record.get("isotopes") or []) == [isotope] and record["experiment_id"] in experiments
                and record["peak"].get("ppm2") is None and "minutes" not in record["peak"]]
        if not mine or mol is None:
            continue
        experiment = experiments[Counter(record["experiment_id"] for record in mine).most_common(1)[0][0]]
        mine = [record for record in mine if record["experiment_id"] == experiment["id"]]
        mhz = experiment["axes"][0].get("frequency_mhz")
        solvent = experiment.get("solvent") or (experiment.get("metadata") or {}).get("solvent") or ""
        about = ", ".join(filter(None, [f"{mhz:.0f} MHz" if mhz else "", str(solvent)]))
        if isotope == "13C":
            items = [f"{value:.1f}" for value in sorted({round(record["peak"]["ppm"], 1) for record in mine}, reverse=True)]
        else:
            multiplets, signals = _multiplets(store, experiment), {}
            for record in mine:
                ppm, span = record["peak"]["ppm"], record["peak"].get("range")
                found = next((item for item in multiplets if item["range_ppm"][0] <= ppm <= item["range_ppm"][1]), None)
                key = found["id"] if found else tuple(span) if span else round(ppm, 2)
                entry = signals.setdefault(key, {"multiplet": found, "ppm": found["ppm"] if found else ppm,
                                                 "range": found["range_ppm"] if found else span, "atoms": set()})
                entry["atoms"].update(atom for atom in record["atom_ids"] if isinstance(atom, int) and 0 <= atom < mol.GetNumAtoms())
            items = []
            for entry in sorted(signals.values(), key=lambda entry: -entry["ppm"]):
                hydrogens = sum(1 if mol.GetAtomWithIdx(atom).GetSymbol() == "H" else mol.GetAtomWithIdx(atom).GetTotalNumHs(includeNeighbors=True)
                                for atom in entry["atoms"])
                found, span = entry["multiplet"], entry["range"]
                if found and found["category"] != "m":
                    couplings = sorted({round(abs(value), 1) for value in found["couplings_hz"]}, reverse=True)
                    pattern = {"br": "br s"}.get(found["category"], found["category"]) + (
                        f", J = {', '.join(f'{value:.1f}' for value in couplings)} Hz" if couplings else "")
                    where = f"{entry['ppm']:.2f}"
                else:
                    pattern = "m"
                    where = f"{max(span):.2f}–{min(span):.2f}" if span else f"{entry['ppm']:.2f}"
                items.append(f"{where} ({pattern}, {hydrogens}H)")
        parts.append(f"{isotope} NMR ({about}) δ " + ", ".join(items))
    return "; ".join(parts) + ("." if parts else "")
