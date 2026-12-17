"""A table of measured shifts of common solvents, reagents and greases.

`screen` turns it into hints for one 1H spectrum. `seen` asks more: with the 13C shifts and the C-H pairs of the
table, which of its compounds have every measured signal present in every kind of spectrum the sample has. Nothing
here says a compound is present; `seen` says its whole measured pattern is there.
"""
from __future__ import annotations

from functools import lru_cache
import hashlib
from importlib.resources import files
import json
import math
import re

import numpy as np

from .models import input_hash
from .processing import normalize_solvent, solvent_metadata_status, RESIDUAL_1H
from .spectral_screen import scan_spectrum

METHOD = "common-impurity-pattern-screen-v1"
KIND = "common-impurity-screen"
TOLERANCE = .025
GASES = {"hydrogen", "methane", "ethane", "ethylene", "propane", "propylene"}


@lru_cache(maxsize=1)
def library():
    raw = files("reactionnmr").joinpath("data/common_impurities.json").read_bytes()
    value = json.loads(raw)
    value["sha256"] = hashlib.sha256(raw).hexdigest()
    return value


# The table's compounds that a chemist uses as a reaction solvent. Its acids, bases and additives (acetic acid,
# pyridine, triethylamine, HMPA, imidazole) are reagents when a scheme draws them.
SOLVENTS = {"1,2-dichloroethane", "1,2-dimethoxyethane", "1,4-dioxane", "2-propanol", "acetone", "acetonitrile", "benzene",
            "chloroform", "cyclohexane", "dichloromethane", "diethyl ether", "diglyme", "dimethyl sulfoxide", "dimethylacetamide",
            "dimethylformamide", "ethanol", "ethyl acetate", "methanol", "n-hexane", "n-pentane", "nitromethane",
            "tert-butyl alcohol", "tetrahydrofuran", "toluene", "water"}


@lru_cache(maxsize=1)
def _names():
    from rdkit import Chem
    found = {}
    for compound in library()["compounds"]:
        molecule = Chem.MolFromSmiles(compound.get("smiles") or "")
        if molecule is not None:
            found.setdefault(Chem.MolToSmiles(molecule), compound["name"])
    return found


def name_of(smiles):
    """The name the table gives a structure ("dichloromethane"), or None when the table does not hold it."""
    from rdkit import Chem
    molecule = Chem.MolFromSmiles(smiles or "")
    return None if molecule is None else _names().get(Chem.MolToSmiles(molecule))


@lru_cache(maxsize=1)
def _by_name():
    return {name.lower(): smiles for smiles, name in _names().items()}


def smiles_of(text):
    """A structure written as SMILES or as one of the table's names (a scheme's reaction solvent is either): its
    canonical SMILES, or None. The name is looked up first; RDKit's parser would log an error for it."""
    from rdkit import Chem, rdBase
    text = str(text or "").strip()
    if not text or text.lower() in _by_name():
        return _by_name().get(text.lower())
    with rdBase.BlockLogs():
        molecule = Chem.MolFromSmiles(text)
    return None if molecule is None else Chem.MolToSmiles(molecule)


def solvent_name(smiles):
    """``name_of`` when the structure is one of the table's solvents (``SOLVENTS``), else None."""
    name = name_of(smiles)
    return name if name in SOLVENTS else None


def mark_solvents(reaction):
    """A reaction record with the common solvents among its reagents also named under ``solvents``, and the first of
    them as the reaction solvent when the scheme named none. A record that already has ``solvents`` is returned as it is.

    A solvent stays in ``reagents`` too: it is still a species in the flask (water hydrolyses, methanol adds), and
    everything that reads the reagents reads it as before. ``solvents`` says only what it is called and shown as.
    """
    if "solvents" in reaction:
        return reaction
    solvents = [smiles for smiles in reaction.get("reagents") or [] if solvent_name(smiles)]
    return dict(reaction, solvents=solvents,
                reaction_solvent=reaction.get("reaction_solvent") or (solvent_name(solvents[0]) if solvents else reaction.get("reaction_solvent")))


def _pattern(signal, peaks, bounds, frequency, step, water=False):
    low, high = bounds
    tolerance = .15 if water else TOLERANCE
    mult = signal["multiplicity"]
    splitting = re.fullmatch(r"(d|t|q|sept), ([\d.]+)", mult)
    if splitting and isinstance(frequency, (int, float)) and frequency > 0:
        n = {"d": 2, "t": 3, "q": 4, "sept": 7}[splitting[1]]
        j = float(splitting[2])
        offsets = (np.arange(n)-(n-1)/2) * j/frequency
        line_tolerance = max(2*step, .75/frequency)
        found = []
        for peak in peaks:
            for offset in offsets:
                center = peak["ppm"]-offset
                if not low-tolerance <= center <= high+tolerance:
                    continue
                selected = [min(peaks, key=lambda p: abs(p["ppm"]-(center+o))) for o in offsets]
                if (len({p["id"] for p in selected}) != n
                        or any(abs(p["ppm"]-(center+o)) > line_tolerance for p, o in zip(selected, offsets))):
                    continue
                weights = np.array([math.comb(n-1, k) for k in range(n)], dtype=float)
                heights = np.array([p["prominence"] for p in selected])
                if np.max(np.abs(heights/heights.max()-weights/weights.max())) > .35:
                    continue
                found.append((sum(p["prominence"] for p in selected), center, selected))
        if not found:
            return None
        _, center, selected = max(found, key=lambda row: row[0])
        detail = "Resolved line spacing and approximate multiplet envelope agree with the table"
    else:
        selected = [p for p in peaks if low-tolerance <= p["ppm"] <= high+tolerance]
        if not selected:
            return None
        main = max(selected, key=lambda p: p["prominence"])
        center = main["ppm"]
        if mult.startswith("s") and not water:
            # Do not identify a line inside a comparable-height multiplet as a
            # reference singlet just because it is near the tabulated position.
            isolation = max(.012, 12/frequency) if isinstance(frequency, (int, float)) and frequency > 0 else .02
            neighbors = [p for p in peaks if p["id"] != main["id"] and abs(p["ppm"]-center) < isolation]
            if any(p["prominence"] > main["prominence"]*.3 for p in neighbors):
                return None
            selected = [main]
        detail = "Shift-region match; multiplicity not independently established"
    return {"environment": signal["environment"], "reference_region_ppm": bounds,
            "observed_ppm": float(center), "multiplicity": mult,
            "peak_ids": [p["id"] for p in selected], "observed_lines_ppm": [p["ppm"] for p in selected],
            "detail": detail, "minimum_snr": min(p["prominence_snr"] for p in selected)}


def screen(axis, data, solvent, *, metadata=None, alignment_status=None, isotope="1H", table=None, scan=None):
    """Hints of common impurities in a 1D 1H spectrum. ``scan``: its picked peaks when already made (``conditioning.peaks``,
    with the medium taken away); else picked here."""
    table = table or library()
    solvent = normalize_solvent(solvent)
    result = {"method": METHOD, "library_sha256": table["sha256"], "source": table["source"],
              "solvent": solvent, "alignment_status": alignment_status, "flags": [],
              "status": "ready", "warnings": [], "tolerance_ppm": TOLERANCE,
              "authoritative": False, "screening_only": True, "presence_confirmed": False}
    if isotope != "1H" or solvent not in table["solvents"]:
        return dict(result, status="unsupported")
    state = solvent_metadata_status(solvent, metadata)
    if alignment_status == "conflict" or state["status"] in ("conflict", "missing"):
        return dict(result, status="needs-solvent-review", warnings=state["warnings"] or ["Confirm conflicting NMR solvent metadata."])
    if alignment_status not in ("aligned", "reviewed"):
        result["warnings"].append("Reference alignment is unconfirmed; impurity hints are provisional.")
    x = np.asarray(axis, dtype=float)
    exclusions = []
    if alignment_status in ("aligned", "reviewed") and solvent in RESIDUAL_1H:
        exclusions = [[RESIDUAL_1H[solvent]-.035, RESIDUAL_1H[solvent]+.035]]
    options = dict(peak_separation_ppm=max(.0005, float(np.median(np.abs(np.diff(x))))*2), excluded_windows=exclusions, tolerance_ppm=TOLERANCE)
    scan = scan(**options) if callable(scan) else scan_spectrum(x, data, "1H", prominence_snr=8, **options)
    peaks = scan["peaks"]
    result["excluded_windows_ppm"] = exclusions
    result["peak_detection_parameters"] = scan["parameters"]
    if not peaks:
        return result
    frequency = (metadata or {}).get("frequency_mhz")
    step = float(np.median(np.abs(np.diff(x))))
    for compound in table["compounds"]:
        if compound["name"] in GASES:
            continue  # gas assignments need reaction-specific evidence
        if normalize_solvent(compound["name"]) == solvent:
            continue  # the chosen NMR solvent is not a hidden impurity candidate
        water = compound["name"] == "water"
        signals = [s for s in compound["signals"] if s["regions_ppm"].get(solvent)
                   and (water or not re.fullmatch(r"[ON]H\d*", s["environment"]))]
        matches, required = [], []
        for signal in signals:
            bounds = signal["regions_ppm"][solvent]
            if bounds[1] < x.min() or bounds[0] > x.max():
                continue
            if any(lo <= bounds[0] and bounds[1] <= hi for lo, hi in exclusions):
                continue
            required.append(signal)
            matched = _pattern(signal, peaks, bounds, frequency, step, water)
            if matched:
                matches.append(matched)
        # Match every diagnostic region. A single line from a many-signal
        # compound, or two environments using the same line, cannot flag it.
        if not matches or len(matches) != len(required):
            continue
        if len(signals) > 1 and len(matches) < 2:
            continue
        if len(matches) > 1 and any(set(a["peak_ids"]) & set(b["peak_ids"])
                                   for i, a in enumerate(matches) for b in matches[i+1:]):
            continue
        if len(matches) == 1 and matches[0]["minimum_snr"] < 20:
            continue
        note = ("Water/HDO position varies with temperature, concentration and exchange; this is a tentative region match."
                if water else "One signal only; other compounds can give the same shift." if len(matches) == 1 else
                "All in-range non-exchangeable reference regions match; overlapping analyte signals can mimic this pattern.")
        result["flags"].append({"name": compound["name"], "label": "Possible " + compound["name"],
            "matches": matches, "matched_regions": len(matches), "expected_regions": len(signals),
            "support": "multiple-region pattern" if len(matches) > 1 else "nonspecific single-region hint",
            "note": note, "presence_confirmed": False})
    for flag in result["flags"]:
        own = {p for m in flag["matches"] for p in m["peak_ids"]}
        flag["ambiguous_with"] = [other["name"] for other in result["flags"] if other is not flag
            and own & {p for m in other["matches"] for p in m["peak_ids"]}]
    result["flags"].sort(key=lambda f: (-f["matched_regions"], len(f["ambiguous_with"]), f["name"]))
    return result


def _inputs(store, experiment_id):
    from .processed_spectra import effective_experiment
    experiment = effective_experiment(store, store.get("experiment", experiment_id))
    processing = store.get("spectrum-processing", experiment["processing_id"]) if experiment.get("processing_id") else {}
    metadata = dict(experiment.get("metadata", {}), name=experiment.get("name", ""),
                    frequency_mhz=experiment.get("axes", [{}])[0].get("frequency_mhz"))
    if processing.get("provenance", {}).get("user_options", {}).get("solvent_confirmed"):
        for field in ("name", "title", "source_name"):
            metadata.pop(field, None)
    solvent = experiment.get("solvent") or metadata.get("solvent")
    from . import conditioning
    key = input_hash({"method": METHOD, "conditioning": conditioning.METHOD, "library": library()["sha256"], "experiment_id": experiment_id,
        "data_hash": experiment["data_hash"], "axis_hash": experiment["axes"][0]["values_hash"],
        "solvent": normalize_solvent(solvent), "metadata": metadata,
        "alignment_status": processing.get("alignment_status")})
    return experiment, processing, metadata, solvent, key


def current_screen(store, experiment_id):
    *_, key = _inputs(store, experiment_id)
    values = store.list(KIND, input_hash=key)
    return values[-1] if values else None


SEEN_METHOD = "residue-seen-v1"
# Around a measured C-H position in an HSQC: the picker merges the lines of one multiplet within 0.06 ppm (1H) and
# 0.3 ppm (13C) into one cross-peak (multispectral.MERGE_PPM), so a cross-peak can sit that far from the centre.
HSQC_TOLERANCE = (.08, .4)
CARBON_TOLERANCE = .3        # ppm around a measured 13C shift in a 13C spectrum
FEWEST_SEEN = 3              # signals in all: one or two fit by chance
FEWEST_GROUPS = 2            # different groups of the compound: one C-H seen in three spectra is still one position
FEWEST_RESOLVED = 2          # with a 1H spectrum alone: multiplets whose line spacing was found, not only a line in a region


def measured(compound, solvent):
    """A table compound's measured positions in one NMR solvent: (C-H positions [1H, 13C], its carbons that bear hydrogen)."""
    pairs = []
    for proton, carbon in compound.get("pairs", []):
        region = compound["signals"][proton]["regions_ppm"].get(solvent)
        shift = compound["carbons"][carbon]["shifts_ppm"].get(solvent)
        if region and shift is not None:
            pairs.append([sum(region) / 2, shift])
    return pairs, sorted({shift for _, shift in pairs})


CARBON_PPM = 1.     # a C-H table row's carbon this near a table compound's C-H carbon (13C moves little with the medium)
PROTON_PPM = .3     # its 1H this near: a concentrated crude moved acetonitrile's CH3 from 2.10 to 1.865, every 1H 0.05-0.09 low
PROTON_SPREAD = .1  # ...and all its matched rows by one 1H offset within this (a medium moves one compound's lines alike;
                    # BHT was offered on rows 0.16 above and 0.27 below its lines, ethyl acetate on another compound's CH3 0.30 off)
PARTNER_PPM = 1.5   # an HMBC carbon of a matched row this near one of its carbons without hydrogen
FEWEST_CARBONS = 2  # carbons seen before it is offered: one carbon within a ppm fits by chance in a crude
BENZENOID = ((6.5, 7.8), (115., 138.))   # an aromatic C-H here (1H, 13C) is one any arene of the crude can give: at least one
                    # of a residue's carbons must lie outside it (imidazole was offered on two such rows of a crude, one
                    # of them its main product's ring CH; toluene and BHT keep their methyls, pyridine its alpha CH)
GENERIC_CLAIMS = 3  # a row this many listed compounds claim is generic (a phenyl CH): evidence of none of them, nor of a
                    # residue (toluene was offered on three phenyl CH rows of a crude's phenylpropyl products)


def by_carbons(rows, solvent, listed=()) -> list[dict]:
    """Table compounds that rows of the C-H table (``connectivity.build``) show by their carbons, offered as proposals to
    test: ``[{"name", "smiles", "rows": [row ids], "sentence"}]``.

    The 1H line of a table compound can sit far from the table's shift in a concentrated crude (acetonitrile's singlet at
    1.865 against 2.10, 0.08 per standard and never named), but its carbons hardly move. So each C-H pair of the table
    needs a row whose carbon is within ``CARBON_PPM``, whose 1H is within ``PROTON_PPM`` and whose edited-HSQC sign fits
    its carbon (CH or CH3 positive, CH2 negative, as the table's rows read it), all its rows at one 1H offset
    (``PROTON_SPREAD``). A row that is another cross-peak's
    lobe (``rows`` leave those out) or that ``GENERIC_CLAIMS`` listed compounds claim is never one, and one of its carbons
    must lie outside the benzenoid C-H region (``BENZENOID``). Its carbons without hydrogen are seen as
    HMBC partners of those rows (``PARTNER_PPM``). It is offered with at least ``FEWEST_CARBONS`` carbons seen and at least
    one of its rows claimed by no listed compound (rows a listed compound explains are not evidence of another: a
    tosyl group's CH3 and ring carbons fit toluene). Left out: water, the NMR solvent, gases, compounds without C-H
    pairs and compounds already listed (canonical SMILES in ``listed``)."""
    from itertools import product

    from rdkit import Chem

    from .connectivity import sign_classes
    from .knowns import _carbon_hydrogens

    found = []
    for compound in library()["compounds"]:
        molecule = Chem.MolFromSmiles(compound.get("smiles") or "")
        if (molecule is None or compound["name"] in GASES or compound["name"] in ("water", solvent)
                or Chem.MolToSmiles(molecule) in set(listed)):
            continue
        options, carbons = [], []
        unjudged = sign_classes(compound["smiles"])[1]   # a large one-bond coupling: its sign says nothing (CH2Cl2)
        for proton, carbon in compound.get("pairs", []):
            region = compound["signals"][proton]["regions_ppm"].get(solvent)
            shift = compound["carbons"][carbon]["shifts_ppm"].get(solvent)
            if not region or shift is None:
                options = []
                break
            h, hydrogens = sum(region) / 2, _carbon_hydrogens(compound["carbons"][carbon]["environment"])
            sign = None if hydrogens is None or unjudged else "+" if hydrogens in (1, 3) else "-"
            hits = [(row, row["h"] - h) for row in rows if abs(row["c"] - shift) <= CARBON_PPM and abs(row["h"] - h) <= PROTON_PPM
                    and (sign is None or row["sign"] in (None, sign)) and len(row["claimed"]) < GENERIC_CLAIMS]
            if not hits:
                options = []
                break
            options.append(hits)
            carbons.append(f"{h:.2f} / {shift:.1f}")
        together = [combination for combination in product(*options)
                    if max(o for _, o in combination) - min(o for _, o in combination) <= PROTON_SPREAD] if options else []
        chosen = [row for row, _ in min(together, key=lambda combination: max(abs(o) for _, o in combination))] if together else []
        if not chosen or all(row["claimed"] for row in chosen):
            continue
        paired = {compound["carbons"][carbon]["shifts_ppm"][solvent] for _, carbon in compound["pairs"]}
        partners = [entry["shifts_ppm"][solvent] for entry in compound.get("carbons", []) if entry["shifts_ppm"].get(solvent) is not None
                    and entry["shifts_ppm"][solvent] not in paired
                    and any(abs(c - entry["shifts_ppm"][solvent]) <= PARTNER_PPM for row in chosen for c in row["hmbc"])]
        generic = lambda h, c: BENZENOID[0][0] <= h <= BENZENOID[0][1] and BENZENOID[1][0] <= c <= BENZENOID[1][1]   # noqa: E731
        telling = bool(partners) or any(not generic(row["h"], row["c"]) for row in chosen)
        if len(paired) + len(partners) < FEWEST_CARBONS or not telling:
            continue
        ids = list(dict.fromkeys(row["id"] for row in chosen))
        found.append({"name": compound["name"], "smiles": compound["smiles"], "rows": ids, "sentence": (
            f"{compound['name']} by its carbons ({', '.join(carbons)} ppm measured in {solvent}"
            + (f"; HMBC to {', '.join(f'{c:.1f}' for c in partners)}" if partners else "")
            + "): a proposal to test, never a result")})
    return found


def _detected(store, table):
    """What each spectrum of the sample shows: [(kind, solvent, detected, window)], and the structures already listed.

    Every 1H, HSQC or HMQC and 13C spectrum of the sample itself is read, also one whose referencing is not yet
    confirmed: a measured pattern does not fit a misreferenced spectrum, so such a spectrum can only say nothing.
    """
    from rdkit import Chem
    from .multispectral import hc_kind, scan_hc
    from .processed_spectra import effective_experiment
    from .knowns import conditioned
    from .spectral_screen import DEFAULT_TOLERANCES

    listed = {Chem.MolToSmiles(molecule) for molecule in (Chem.MolFromSmiles(candidate.get("smiles") or "")
                                                          for candidate in store.list("candidate")) if molecule is not None}
    spectra = []
    analysis = (store.list("analysis") or [{}])[-1]
    for original in store.list("experiment"):
        experiment = effective_experiment(store, original)
        if (original.get("role") != "target" or experiment.get("sample_relation", "same_sample") != "same_sample"
                or experiment.get("sample_id", analysis.get("sample_id")) != analysis.get("sample_id")
                or experiment.get("sample_state", analysis.get("sample_state")) != analysis.get("sample_state")):
            continue   # another tube or preparation, as the comparison itself leaves it out
        solvent = normalize_solvent(experiment.get("solvent") or experiment.get("metadata", {}).get("solvent"))
        if solvent not in table["solvents"]:
            continue
        axes = [store.read_array(axis["values_hash"]) for axis in experiment["axes"]]
        if experiment["dimension"] == 1 and experiment["isotopes"] == ["1H"]:
            _, processing, metadata, _, _ = _inputs(store, original["id"])
            spectra.append(("1H", solvent, (axes[0], store.read_array(experiment["data_hash"]), metadata,
                                           processing.get("alignment_status")), None))
        elif experiment["dimension"] == 2 and set(experiment["isotopes"]) == {"1H", "13C"} and hc_kind(experiment) in ("HSQC", "HMQC"):
            scan = scan_hc(experiment, axes, store.read_array(experiment["data_hash"]), DEFAULT_TOLERANCES)
            order = [experiment["isotopes"].index("1H"), experiment["isotopes"].index("13C")]
            spectra.append(("HSQC", solvent, [peak["positions"] for peak in scan["peaks"]],
                            [sorted((float(axes[index].min()), float(axes[index].max()))) for index in order]))
        elif experiment["dimension"] == 1 and experiment["isotopes"] == ["13C"] and str(experiment.get("kind", "")).upper() == "13C":
            scan = conditioned(store, experiment, tolerance_ppm=DEFAULT_TOLERANCES["13C"])
            spectra.append(("13C", solvent, [peak["ppm"] for peak in scan["peaks"]], sorted((float(axes[0].min()), float(axes[0].max())))))
    return spectra, listed


def seen(store, table=None, detected=None):
    """Table compounds whose whole measured pattern is in the sample's spectra, most signals first.

    An HSQC or HMQC is asked for a cross-peak at every measured C-H position inside its window, a 13C spectrum for a
    line at every carbon that bears hydrogen, a 1H spectrum for every reference region with its line pattern
    (`screen`'s flag). The HSQC and the 13C spectrum decide: when either can check a compound and a signal is
    missing, the compound is not seen. A 1H spectrum only adds, because crowding breaks a line pattern without the
    compound being absent; where the sample has nothing else, the 1H spectrum must show every region, at least
    `FEWEST_RESOLVED` of them as multiplets with the table's line spacing (a singlet or an unresolved multiplet is one
    line in a region, which a crowded spectrum supplies by chance). At least `FEWEST_SEEN` signals must be seen in
    all, from at least `FEWEST_GROUPS` different groups of the compound. Left out: mixtures without a structure, compounds without carbon,
    the NMR solvent, gases, and structures already on the compound list. ``table`` replaces the bundled table and
    ``detected`` a previous `_detected` (both for measuring chance matches).
    """
    from rdkit import Chem

    table = table or library()
    spectra, listed = detected or _detected(store, table)
    flags = [{flag["name"]: (flag["matched_regions"], sum(match["detail"].startswith("Resolved") for match in flag["matches"])) for flag in screen(
                  found[0], found[1], solvent, metadata=found[2], alignment_status=found[3], table=table)["flags"]}
             if kind == "1H" else None for kind, solvent, found, _ in spectra]
    result = []
    for compound in table["compounds"]:
        if not compound.get("smiles") or compound["name"] in GASES:
            continue
        molecule = Chem.MolFromSmiles(compound["smiles"])
        if not any(atom.GetAtomicNum() == 6 for atom in molecule.GetAtoms()) or Chem.MolToSmiles(molecule) in listed:
            continue
        evidence, resolved = {}, 0
        for (kind, solvent, found, window), flagged in zip(spectra, flags):
            if normalize_solvent(compound["name"]) == solvent:
                continue
            pairs, carbons = measured(compound, solvent)
            if kind == "1H":
                matched, lines = flagged.get(compound["name"], (0, 0))
                resolved = max(resolved, lines)
            elif kind == "HSQC":
                inside = [(h, c) for h, c in pairs if window[0][0] <= h <= window[0][1] and window[1][0] <= c <= window[1][1]]
                hits = sum(any(abs(peak[0] - h) <= HSQC_TOLERANCE[0] and abs(peak[1] - c) <= HSQC_TOLERANCE[1] for peak in found)
                           for h, c in inside)
                matched = None if not inside else hits if hits == len(inside) else 0
            else:
                inside = [c for c in carbons if window[0] <= c <= window[1]]
                hits = sum(any(abs(peak - c) <= CARBON_TOLERANCE for peak in found) for c in inside)
                matched = None if not inside else hits if hits == len(inside) else 0
            if matched is not None:
                evidence[kind] = max(evidence.get(kind, 0), matched)
        deciding = [evidence[kind] for kind in ("HSQC", "13C") if kind in evidence]
        if (deciding and not all(deciding)) or (not deciding and resolved < FEWEST_RESOLVED):
            continue
        evidence = {kind: count for kind, count in evidence.items() if count}
        if evidence and max(evidence.values()) >= FEWEST_GROUPS and sum(evidence.values()) >= FEWEST_SEEN:
            result.append({"name": compound["name"], "smiles": Chem.MolToSmiles(molecule), "kind": compound.get("kind", "residue"),
                           "seen": evidence, "signals": sum(evidence.values()),
                           "source": compound.get("source") or "doi " + table["source"]["doi"]})
    return sorted(result, key=lambda entry: (-entry["signals"], entry["name"]))


def register_seen(controller, entries):
    """Add table compounds that `seen` returned to the compound list; returns the new candidates' ids."""
    added = []
    for entry in entries:
        role = "Internal standard" if entry["kind"] == "standard" else "Solvent or workup residue"
        parts = ", ".join(f"{count} in the {kind}" for kind, count in entry["seen"].items())
        before = {candidate["id"] for candidate in controller.store.list("candidate")}
        candidate = controller.add_structure(entry["smiles"], entry["name"][:1].upper() + entry["name"][1:], source="Residue table · " + role)
        candidate["generation_provenance"] = [*candidate.get("generation_provenance", []), {
            "method": SEEN_METHOD, "role": role, "reference": entry["source"],
            "reason": entry.get("reason") or f"Every measured signal of {entry['name']} is in the sample's spectra ({parts}). Measured shifts: {entry['source']}."}]
        controller.store.put("candidate", candidate)
        if candidate["id"] not in before:
            added.append(candidate["id"])
    if added:
        controller.change("Residues whose measured signals are all seen were added to the compound list", candidates=True)
    return added


def list_seen(controller):
    """Analyze's step: list every table compound whose whole measured pattern is in the sample; returns the new ids."""
    from .processed_spectra import ensure_processing

    for experiment in controller.store.list("experiment"):
        ensure_processing(controller.store, experiment["id"])
    return register_seen(controller, seen(controller.store))


def list_explained(controller, sample_ids):
    """Analyze's step after the first comparison: list every small molecule the knowns found explaining a signal of a
    compared timepoint (``knowns.SMALL_MOLECULES``: acetic acid, acetone, methanol, each by a methyl singlet with its
    cross-peak; isopropanol by its methyl doublet and CH septet with both cross-peaks) as a solvent or workup residue, so that it carries a word and an amount like any listed compound
    (contaminants are listed as compounds, with where they come from). Not where a listed compound still in play
    (found, unclear or indistinguishable in that timepoint's comparison) predicts that signal (``_signal_predicted``):
    it may be that compound's. Returns the new candidates' ids."""
    from .knowns import ONE_LINE, SMALL_MOLECULES, explained
    from .screening_workflow import saved_screen
    smiles_of = {name: smiles for smiles, name in SMALL_MOLECULES} | {name: smiles for smiles, name, _ in ONE_LINE}
    found = {}
    for sample_id in sample_ids:
        kinds = {item["id"]: item.get("kind") or "/".join(item.get("isotopes") or []) for item in controller.store.list("experiment")}
        rows = [row for row in explained(controller.store, sample_id) if row["owner"] in smiles_of]
        screen = saved_screen(controller.store, sample_id) or {}
        playing = {row["candidate_id"] for row in screen.get("results", [])
                   if (row.get("distinct") or {}).get("status") in ("found", "unclear", "indistinguishable")}
        playing |= {item["id"] for item in controller.store.list("candidate") if item.get("form_of") in playing}   # its forms (a salt)
        predicted = _predicted_signals(controller.store, playing)
        for owner in {row["owner"] for row in rows}:
            mine = [row for row in rows if row["owner"] == owner]
            line = next((row["corrected"][0] for row in mine if len(row["corrected"]) == 1), None)
            carbon = next((row["corrected"][1] for row in mine if len(row["corrected"]) == 2
                           and kinds.get(row["experiment_id"]) in ("HSQC", "HMQC")), None)   # its own C-H
            neighbour = next((row["corrected"][1] for row in mine if len(row["corrected"]) == 2
                              and kinds.get(row["experiment_id"]) not in ("HSQC", "HMQC")), None)   # an HMBC's carbon
            alone = next((row["why"] for row in mine if row.get("basis") == "one line"), None)   # named by its line alone
            if line is None or (alone is None and _signal_predicted(predicted, line, carbon, neighbour)):
                continue
            entry = found.setdefault(owner, {"name": owner, "smiles": smiles_of[owner], "kind": "residue", "seen": {},
                                             "source": "doi " + library()["source"]["doi"]})
            if alone:
                entry["reason"] = alone[:1].upper() + alone[1:] + "."
            for row in mine:
                kind = kinds.get(row["experiment_id"], "spectrum")
                entry["seen"][kind] = entry["seen"].get(kind, 0) + 1
    return register_seen(controller, list(found.values()))


BACKGROUND_SOURCE = "Knowns · "   # the source of list_background's rows, which the Analysis's report keeps (analysis_report._owned)


def list_background(controller, sample_ids):
    """Analyze's step after the first comparison: a row for each of what the knowns name in a compared timepoint that
    is no compound of the list (``knowns.KNOWN_ONLY``): the NMR solvent's residual line, water and grease. Each is
    marked ``background``, carries the knowns' word and reason (``known_word``: found; grease tentative; ``hidden`` for a
    residual whose line lies under other signals) and is never predicted or compared (solvent and grease show in
    the structure window). Returns the new candidates' ids."""
    from .knowns import GREASE, NMR_SOLVENT, WATER, explained
    table = {item["name"]: item.get("smiles") for item in library()["compounds"]}
    grease = {name: (label, smiles) for name, label, smiles in GREASE}
    wanted, rows = {}, {sample_id: explained(controller.store, sample_id) for sample_id in sample_ids}
    for sample_id in sample_ids:
        for row in rows[sample_id]:
            owner, why = row["owner"], row.get("why") or ""
            if owner == NMR_SOLVENT and why:
                solvent = why.split(" ")[1] if why.startswith("residual ") else None
                smiles = table.get(solvent) if solvent else None
                if smiles:
                    wanted.setdefault(smiles, (f"{solvent[:1].upper()}{solvent[1:]} (residual of the NMR solvent)", "nmr solvent", "found", why, owner, False))
            elif owner == WATER:
                wanted.setdefault("O", ("Water", "water", "found", why, owner, False))
            elif owner in grease:
                label, smiles = grease[owner]
                wanted.setdefault(smiles, (label, "grease", "tentative", why[:1].upper() + why[1:] + ".", owner, False))
    for sample_id in sample_ids:   # after every tube's own lines: a residual pinned in one tube is Found
        _residual_and_tms(controller.store, sample_id, rows[sample_id], table, wanted)
    from .knowns import _canonical
    before = {candidate["id"] for candidate in controller.store.list("candidate")}
    listed = {_canonical(candidate.get("smiles")) for candidate in controller.store.list("candidate")
              if not str(candidate.get("source") or "").startswith(BACKGROUND_SOURCE)}   # the chemist's or the scheme's own: left as they are
    added = []
    for smiles, (name, kind, state, why, owner, hidden) in wanted.items():
        if _canonical(smiles) in listed:
            continue
        candidate = controller.add_structure(smiles, name, source=BACKGROUND_SOURCE + kind)
        candidate.update(background=kind, known_owner=owner, known_word={"state": state, "reason": why[:1].upper() + why[1:], "hidden": hidden})
        controller.store.put("candidate", candidate)
        if candidate["id"] not in before:
            added.append(candidate["id"])
    if added:
        controller.change("The NMR solvent's residual, water and grease the knowns name were added to the compound list", candidates=True)
    return added


TMS, TMS_PPM = "C[Si](C)(C)C", 0.02   # a picked 1H line this close to 0.00 (after referencing) is the tube's TMS


def _residual_and_tms(store, sample_id, rows, table, wanted):
    """``list_background``'s rows the knowns' lines do not give: a deuterated solvent always carries
    its residual, so where its line was not pinned (under aromatics, say) it is still listed, Found,
    marked hidden and with no amount; and a picked 1H line within ``TMS_PPM`` of 0.00
    that nothing else explains is TMS, Found."""
    from .knowns import NMR_SOLVENT, _peaks, _sample, reference
    from .processing import RESIDUAL_1H
    experiments, scans, solvent, _ = _sample(store, sample_id)
    if solvent in RESIDUAL_1H and table.get(solvent):
        wanted.setdefault(table[solvent], (f"{solvent[:1].upper()}{solvent[1:]} (residual of the NMR solvent)", "nmr solvent", "found",
                                           f"Residual of the NMR solvent, always in the tube; its line at {RESIDUAL_1H[solvent]:.2f} ppm is "
                                           "hidden under other signals, so it is given no amount.", NMR_SOLVENT, True))
    offsets, taken = reference(store, sample_id), {row["peak_id"] for row in rows}
    for experiment in experiments:
        if experiment.get("dimension") == 2 or list(experiment.get("isotopes") or [])[:1] != ["1H"]:
            continue
        shift = offsets[experiment["id"]]["offset_ppm"].get("1H", 0.)
        line = next((position[0] + shift for peak_id, position, _ in _peaks(scans[experiment["id"]])
                     if peak_id not in taken and abs(position[0] + shift) <= TMS_PPM), None)
        if line is not None:
            wanted.setdefault(TMS, ("Tetramethylsilane (TMS)", "tms", "found", f"TMS, a singlet at {line:.3f} ppm.", "tms", False))


PREDICTED_H_PPM, PREDICTED_C_PPM, PREDICTED_H_FEWEST =.25, 3., 2   # a listed compound's predicted C-H this close to the
# small molecule's cross-peak (about a prediction's error: DBU's ring CH2, 63 % protonated, sat at 1.94 / 20.9 against its
# predicted 1.78 / 20.5), or (named through an HMBC, no own cross-peak) this many of its hydrogens near the line


def _predicted_signals(store, identifiers) -> list[tuple[list[float], list[tuple[float, float]], list[float]]]:
    """(1H shifts, one per hydrogen; predicted HSQC cross-peaks (1H, 13C); 13C shifts) of each of ``identifiers`` from
    its latest completed prediction; the small molecules themselves left out."""
    from .knowns import SMALL_MOLECULES, _canonical
    from .multispectral import hc_signals
    small = {_canonical(smiles) for smiles, _ in SMALL_MOLECULES}
    keep = {item["id"]: item for item in store.list("candidate") if item["id"] in identifiers and _canonical(item.get("smiles")) not in small}
    latest = {}
    for record in sorted(store.list("prediction", status="completed"), key=lambda record: record.get("created_at", "")):
        if record.get("candidate_id") in keep:
            latest[record["candidate_id"]] = record
    found = []
    for identifier, record in latest.items():
        protons, carbons = ([row["shift_ppm"] for row in (record.get("bundle") or {}).get("resonances", {}).get(nucleus, [])
                             if isinstance(row.get("shift_ppm"), (int, float))] for nucleus in ("1H", "13C"))
        try:
            molecule = store.get("molecule", keep[identifier].get("molecule_id"))
            crosspeaks = [tuple(item[:2]) for item in hc_signals(molecule, record)]
        except Exception:   # no molecule record or no pairing: the hydrogens alone
            crosspeaks = []
        found.append((protons, crosspeaks, carbons))
    return found


def _signal_predicted(predicted, line, carbon=None, neighbour=None) -> bool:
    """Whether a listed compound in play may own the small molecule's signal: one of its predicted C-H cross-peaks near
    the small molecule's own cross-peak or, named through an HMBC (``neighbour``: that cross-peak's carbon),
    ``PREDICTED_H_FEWEST`` of its hydrogens near the line with a carbon of its own near the neighbour (DMA's CH3CO was
    named acetic acid, a product's OCH3 methanol, DBU's ring CH2 at 1.94 / 20.9 acetic acid, and each cost the listed
    compound its signals; CH3CN's methyl, its nitrile far from a carbonyl, keeps no acid's from it)."""
    if carbon is not None:
        return any(abs(h - line) <= PREDICTED_H_PPM and abs(c - carbon) <= PREDICTED_C_PPM for _, crosspeaks, _ in predicted for h, c in crosspeaks)
    return any(sum(abs(value - line) <= PREDICTED_H_PPM for value in protons) >= PREDICTED_H_FEWEST
               and (neighbour is None or any(abs(value - neighbour) <= PREDICTED_C_PPM for value in carbons))
               for protons, _, carbons in predicted)
