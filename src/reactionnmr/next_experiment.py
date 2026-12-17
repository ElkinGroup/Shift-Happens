"""Which further experiment is predicted to help with what the acquired spectra leave open.

The screen calls compounds indistinguishable when every signal one of them predicts in the acquired spectra
is also predicted for another (``screening_workflow._judge``). Here the same rule is applied to spectra
the sample does not have yet: a predicted signal is a compound's own when no other listed compound predicts one
within ``UNIQUE_UNITS`` nominal prediction errors. Every experiment in which a compound of a case gains a signal
of its own is listed with that signal, for the chemist to choose from; when none does, that is said.

NMR solvents are listed the same way from 1H predictions in the other solvents, with a narrower margin
(``SOLVENT_CLEAR_PPM``): the question there is whether two peaks come apart, not whether a position identifies
a compound.

A recommendation is a prediction about predictions. ``CATALOGUE`` and ``SOLVENT_CHECKED`` say what each kind was
checked on, and the app shows that text beside the recommendation.
"""
from __future__ import annotations

from . import equivalence

from html import escape
import math

import numpy as np

from .models import input_hash, timestamp
from .multispectral import PATTERN_UNITS, cosy_signals, expected_hc, hc_kind, hc_signals, hmbc_carbon_signals
from .screening_workflow import UNIQUE_UNITS, is_deptq

METHOD = "next-experiment-v5"
KIND = "next-experiments"
SOLVENT_CLEAR_PPM = 0.1   # two 1H signals predicted this far apart in another solvent are listed as coming apart there
SHIFTS_KIND, SHIFTS_METHOD = "solvent-shifts", "solvent-shifts-v1"
# The solvents CSP5 has a proton model for, as `processing.normalize_solvent` names them and as a chemist reads them.
SOLVENT_NAMES = {"chloroform": "chloroform-d", "methanol": "methanol-d₄", "dimethylsulfoxide": "DMSO-d₆", "water": "D₂O",
                 "benzene": "benzene-d₆", "dichloromethane": "dichloromethane-d₂", "acetonitrile": "acetonitrile-d₃",
                 "acetone": "acetone-d₆", "tetrahydrofuran": "THF-d₈", "dmfd7": "DMF-d₇", "pyridined5": "pyridine-d₅",
                 "tfad": "TFA-d", "c2d2cl4": "1,1,2,2-tetrachloroethane-d₂"}

# In the order shown when two experiments help the same number of compounds: shortest first. ``scored`` says whether
# the app reads and scores the experiment once acquired; ``checked`` is what is said with the recommendation of how far
# it was tested ("" for nothing).
CATALOGUE = {
    "HSQC": {"name": "HSQC", "units": ("1H", "13C"), "scored": True, "time": "tens of minutes",
             "checked": ""},
    "COSY": {"name": "COSY", "units": ("1H", "1H"), "scored": True, "time": "minutes",
             "checked": "Checked on synthetic spectra only."},
    "HMBC": {"name": "HMBC", "units": ("1H", "13C"), "scored": True, "time": "tens of minutes to an hour",
             "checked": "An HMBC can confirm a compound; a missing cross-peak does not rule one out."},
    "13C": {"name": "¹³C", "units": ("13C",), "scored": True, "time": "an hour or more for a dilute crude",
            "checked": "Not checked on real mixtures. The app's ranking uses carbons that bear hydrogens; a carbon without "
                       "hydrogens (C=O, C≡N) is compared by eye."},
    "19F": {"name": "¹⁹F", "units": (), "scored": False, "time": "minutes",
            "checked": "Not checked. The app has no ¹⁹F shift predictions and does not score the spectrum: "
                       "look for whether the compound's signals are there."},
    "31P": {"name": "³¹P", "units": (), "scored": False, "time": "minutes",
            "checked": "Not checked. The app has no ³¹P shift predictions and does not score the spectrum: "
                       "look for whether the compound's signals are there."},
}
SOLVENT_CHECKED = ("On a public table of 49 small compounds, two overlapping signals predicted 0.1 ppm or more apart in "
                   "another solvent were measured 0.05 ppm or more apart there in 204 of 245 cases. Not checked on mixtures.")
NO_SOLVENT = ("No solvent is predicted to bring a ¹H signal of these compounds 0.1 ppm clear of the other listed "
              "compounds' signals. A solvent change is not predicted to help.")
# Solvents left out of the solvent advice for a compound that would dissolve poorly in them:
# rules of thumb from the structure, not a solubility prediction.
POLAR_LOGP, POLAR_DONORS = 0., 4         # logP below this, or this many OH/NH: polar (a glycoside, a polyol, a salt)
LIPOPHILIC_LOGP, LIPOPHILIC_DONORS = 2., 3   # logP above this with fewer OH/NH than this: not for D2O
NONPOLAR_SOLVENTS = ("benzene", "chloroform", "dichloromethane", "c2d2cl4", "tetrahydrofuran")
SOLUBILITY_CHECKED = ("A rule of thumb from the structure (Crippen logP and the count of OH and NH groups), not a "
                      "solubility measurement or prediction. Not checked.")
SHARED = "share every predicted signal in the spectra acquired"
UNCLEAR = "has peaks near its own predicted signals, but not close enough to count"
TRADED = "explain the same ¹H signals"
LOOKALIKE = "are isomers judged only tentatively, and most of their predicted HSQC signals coincide"
LOOKALIKE_SHARE = .5   # a tentative compound's look-alike: an isomer with at least this share of its predicted HSQC signals
CLEAR_UNITS = 2 * UNIQUE_UNITS   # an own signal this far from every other compound's separates clearly; ranks first
FIFTH_PEAK_NOISE = 500.   # an HSQC whose fifth strongest peak stands under this many times the noise: more material or scans
SOLVENT_BAND_NOISE = 50.  # a reaction-solvent cross-peak this many times the noise raises the map along its 1H column
SOLVENT_BAND_PPM = .15    # and hides what lies this close to it in 1H (its t1 ridge and wings)
SEEN_PPM = (.03, .5)      # a predicted cross-peak with a picked one this close (1H, 13C) was seen


def acquired(experiments):
    """The experiments a sample already has, by catalogue name (plus "1H")."""
    kinds = set()
    for experiment in experiments:
        isotopes = experiment.get("isotopes", [])
        if experiment.get("dimension") == 2 and hc_kind(experiment):
            kinds.add("HSQC" if hc_kind(experiment) in ("HSQC", "HMQC") else "HMBC")
        elif experiment.get("dimension") == 2 and isotopes == ["1H", "1H"] and "COSY" in str(experiment.get("kind", "")).upper():
            kinds.add("COSY")
        elif experiment.get("dimension") == 1 and isotopes[:1] in (["13C"], ["19F"], ["31P"], ["1H"]):
            # A DEPT-135 or -90 is not a full 13C spectrum (no carbon without hydrogens); a DEPTQ shows every carbon.
            if isotopes[0] != "13C" or str(experiment.get("kind", "")).upper() == "13C" or is_deptq(experiment):
                kinds.add(isotopes[0])
    return kinds


def _environment(atom):
    """A carbon's place in the structure in a chemist's words."""
    hydrogens = atom.GetTotalNumHs(includeNeighbors=True)
    group = "C" if not hydrogens else "CH" if hydrogens == 1 else f"CH{'₂' if hydrogens == 2 else '₃'}"
    bonds = [(bond.GetBondTypeAsDouble(), bond.GetOtherAtom(atom).GetSymbol()) for bond in atom.GetBonds()]
    if (2.0, "O") in bonds:
        return "C=O" if not hydrogens else "CHO"
    if (3.0, "N") in bonds:
        return "C≡N"
    if atom.GetIsAromatic():
        return "aromatic " + group
    if (2.0, "C") in bonds:
        return "alkene " + group
    double = next((symbol for order, symbol in bonds if order == 2.0), None)
    if double:   # C=N, C=S, an ylide carbon
        return f"{group}={double}"
    hetero = next((symbol for _, symbol in bonds if symbol in ("O", "N", "S")), "")
    return hetero + group


def _mol(molecule):
    from rdkit import Chem
    return Chem.MolFromMolBlock((molecule or {}).get("molblock") or "", removeHs=False)


def _carbon_environments(molecule):
    mol = _mol(molecule)
    if mol is None:
        return {}
    return {atom_id: _environment(atom) for atom, atom_id in zip(mol.GetAtoms(), molecule.get("atom_ids", []))
            if atom.GetAtomicNum() == 6}


def _label(position, pairs, environments):
    """The carbon environment of the predicted H-C pair nearest a pattern position."""
    if not pairs:
        return ""
    nearest = min(pairs, key=lambda pair: (round(abs(pair["positions"][1] - position[1]), 1), abs(pair["positions"][0] - position[0])))
    return environments.get(nearest["atom_pairs"][0][1], "")


def predicted(kind, molecule, source):
    """A compound's predicted signals in one experiment: ``[{"position", "what"}]``.

    HSQC, HMBC and COSY signals are the ones the screen will match once the spectrum is acquired. A 13C
    spectrum lists every carbon once per symmetry class. For 19F and 31P there are no shift predictions:
    the one entry says how many signals the structure has.
    """

    environments = _carbon_environments(molecule)
    if kind in ("HSQC", "HMBC"):
        pairs, _ = expected_hc(molecule, source, kind)
        positions = hc_signals(molecule, source) if kind == "HSQC" else hmbc_carbon_signals(molecule, source)
        return [{"position": list(position), "what": _label(position, pairs, environments)} for position in positions]
    if kind == "COSY":
        return [{"position": list(position), "what": "coupled hydrogens"} for position in cosy_signals(molecule, source)]
    mol = _mol(molecule)
    if mol is None or not source:
        return []
    ranks = list(equivalence.ranks(mol))
    if kind == "13C":
        same = dict(zip(molecule.get("atom_ids", []), ranks))
        classes = {}
        for row in source.get("bundle", {}).get("resonances", {}).get("13C", []):
            ppm = row.get("shift_ppm")
            for atom_id in row.get("atom_ids", []):
                if atom_id in same and isinstance(ppm, (int, float)) and math.isfinite(ppm):
                    classes.setdefault(same[atom_id], []).append((float(ppm), atom_id))
        return sorted(({"position": [float(np.mean([ppm for ppm, _ in rows]))], "what": environments.get(rows[0][1], "")}
                       for rows in classes.values()), key=lambda signal: signal["position"])
    if kind in ("19F", "31P"):
        number = {"19F": 9, "31P": 15}[kind]
        count = len({rank for atom, rank in zip(mol.GetAtoms(), ranks) if atom.GetAtomicNum() == number})
        return [{"position": [], "what": f"{count} signal{'s' if count != 1 else ''}"}] if count else []
    return []


def own_signals(patterns, kind):
    """For each compound, the predicted signals that no other listed compound predicts nearby.

    ``patterns`` maps compound id to its ``predicted`` signals. Each own signal carries ``margin``: the distance to
    the nearest signal of any other compound in nominal prediction errors (None when the others predict nothing).
    For 19F and 31P a compound's signals are its own only when no other compound holds that nucleus.
    """
    units = np.array([PATTERN_UNITS[nucleus] for nucleus in CATALOGUE[kind]["units"]], dtype=float)
    result = {}
    for identifier, signals in patterns.items():
        others = [(other, signal) for other, values in patterns.items() if other != identifier for signal in values]
        own = []
        for signal in signals:
            if not len(units):
                if not others:
                    own.append(dict(signal, margin=None, nearest=None))
                continue
            distances = [(float(np.sqrt((((np.array(signal["position"]) - np.array(position["position"])) / units) ** 2).sum())),
                          other, position) for other, position in others]
            margin, other, position = min(distances, key=lambda item: item[0]) if distances else (None, None, None)
            if margin is None or margin > UNIQUE_UNITS:
                own.append(dict(signal, margin=margin, nearest=None if other is None else
                                {"compound": other, "position": position["position"], "what": position["what"]}))
        result[identifier] = sorted(own, key=lambda signal: -(signal["margin"] or math.inf))
    return result


def cases(rows, hsqc=None, formulas=None):
    """What the acquired spectra leave open, from the screen's rows: ``[{"compounds": [...], "reason": ...}]``.

    Compounds without a signal of their own form one case with the open compounds they share signals with. A
    compound whose own signals were neither seen nor missing is a case by itself. Where no HSQC, 13C or COSY
    spectrum exists, a compound the 1H mixture fit cannot settle joins the compounds it trades with.

    A tentative compound in no case yet joins its nearest look-alike (``look_alike``: an isomer, by ``formulas``,
    whose predicted HSQC signals in ``hsqc`` mostly coincide with its own): two regioisomers that a 1H spectrum
    seems to separate are still open (the tarragon example's dihydrochalcones). Only isomers: compounds of different
    formula differ in mass, which the LC-MS advice covers, and in a crude many share aromatic CH positions.
    """
    from .result_text import result
    status = {row["candidate_id"]: (row.get("distinct") or {}).get("status") for row in rows}
    links, single = [], []
    for row in rows:
        identifier, distinct, fit = row["candidate_id"], row.get("distinct") or {}, row.get("mixture_fit") or {}
        if distinct.get("status") == "indistinguishable":
            links.append(({identifier, *(i for i in distinct.get("shares_with", []) if status.get(i) == "indistinguishable")}, SHARED))
        elif distinct.get("status") == "unclear":
            single.append({"compounds": [identifier], "reason": UNCLEAR})
        elif not distinct and fit.get("call") == "undetermined" and fit.get("trades_with"):
            links.append(({identifier, *fit["trades_with"]}, TRADED))
    taken = {identifier for members, _ in links for identifier in members} | {case["compounds"][0] for case in single}
    for row in rows:
        if row["candidate_id"] not in taken and result(row)[0] == "tentative":
            formula = (formulas or {}).get(row["candidate_id"])
            other = look_alike(row["candidate_id"], {key: value for key, value in (hsqc or {}).items()
                                                     if formula and (formulas or {}).get(key) == formula})
            if other is not None:
                links.append(({row["candidate_id"], other}, LOOKALIKE))
    merged = []
    for members, reason in links:
        for group in [group for group in merged if group[0] & members]:
            members |= group[0]
            reason = group[1] if group[1] != LOOKALIKE else reason   # a stronger reason is kept for the whole group
            merged.remove(group)
        merged.append((members, reason))
    return [{"compounds": sorted(members), "reason": reason} for members, reason in merged] + single


def reagent_ions(candidates):
    """Ids of the scheme's reagent ions and of listed compounds that are the same species uncharged: no advice is given
    for them. On real crudes the advice asked to spike with acetate (from sodium acetate) while the question was which
    product formed."""
    from rdkit import Chem
    from rdkit.Chem.MolStandardize import rdMolStandardize

    uncharger = rdMolStandardize.Uncharger()

    def neutral(smiles):
        mol = Chem.MolFromSmiles(smiles or "")
        return Chem.MolToSmiles(uncharger.uncharge(mol)) if mol is not None else None

    def charged(smiles):
        mol = Chem.MolFromSmiles(smiles or "")
        return mol is not None and any(atom.GetFormalCharge() for atom in mol.GetAtoms())

    ions = {neutral(c.get("smiles")) for c in candidates if "reagent" in (c.get("source") or "").lower() and charged(c.get("smiles"))}
    ions.discard(None)
    return {c["id"] for c in candidates if neutral(c.get("smiles")) in ions}


def sample_quality(store, screen, experiments, open_ids, hsqc, solvents, names, lcms_only_seen=False):
    """Sentences on the sample itself, given before any further experiment: whether an HSQC is too weak to show what is
    open (its fifth strongest peak under ``FIFTH_PEAK_NOISE`` times the noise, with ``knowns.reach``) and whether the reaction solvent hides an open
    compound's cross-peak (said only when it hides an open compound's peak). ``open_ids`` are the open compounds' ids,
    ``hsqc`` the listed compounds' predicted HSQC signals, ``solvents`` the ids of the reaction's solvents. A weak map is
    said only when something could still be shown: a compound left open, or one seen by LC-MS alone
    (``lcms_only_seen``); where every listed compound is found it would be noise (advice only where concentration
    is the cause)."""
    from .knowns import explained, reach

    lines = []
    own_sample = ((store.list("analysis") or [{}])[-1]).get("sample_id") if store is not None else None
    known_peaks = {}   # per sample: the picked peaks the solvents, the standard and their artifacts account for
    rows = {row["candidate_id"]: row for row in screen.get("results", [])}
    scans = {scan.get("experiment_id"): scan for scan in screen.get("scans", [])}
    for experiment in experiments:
        scan = scans.get(experiment["id"])
        if experiment.get("dimension") != 2 or scan is None or not scan.get("peaks"):
            continue
        found = reach(store, experiment["id"])
        if not found or found["kind"] not in ("HSQC", "HMQC") or not found.get("noise"):
            continue
        label = found["kind"]
        sample = experiment.get("sample_id") or own_sample
        if sample not in known_peaks:
            try:
                known_peaks[sample] = {(item["experiment_id"], item.get("peak_id")) for item in explained(store, sample)}
            except Exception:   # knowns could not read this sample: every peak counts, as before
                known_peaks[sample] = set()
        # the fifth strongest cross-peak no known explains: on crudes with the solvent left in, the five strongest were
        # DMA's and the standard's, so the map read "strong" while it showed nothing below 10 % of the standard
        heights = sorted((abs(peak["magnitude"]) / found["noise"] for peak in scan["peaks"] if not peak.get("by_chemist")
                          and (experiment["id"], peak.get("id")) not in known_peaks[sample]), reverse=True)
        if (open_ids or lcms_only_seen) and len(heights) >= 5 and heights[4] < FIFTH_PEAK_NOISE:
            factor = FIFTH_PEAK_NOISE / heights[4]
            lines.append(f"{label}: its fifth strongest cross-peak that no solvent or standard explains stands only "
                         f"{heights[4]:.0f} times above the noise. "
                         f"{found['sentence']} A sample about {factor:.1f} times more concentrated, or about {factor ** 2:.0f} "
                         "times the scans, is predicted to help. Checked by adding noise to three real tubes; no tube was acquired twice.")
        own = {solvent: [signal["position"] for signal in hsqc.get(solvent, []) if signal["position"]] for solvent in solvents}
        if not open_ids:   # a hidden cross-peak needs an open compound
            continue
        loud = [(peak["positions"], solvent) for peak in scan["peaks"] if abs(peak["magnitude"]) / found["noise"] >= SOLVENT_BAND_NOISE
                for solvent, positions in own.items()
                if any(abs(peak["positions"][0] - h) <= 2 * SEEN_PPM[0] and abs(peak["positions"][1] - c) <= 2 for h, c in positions)]
        for identifier in [identifier for identifier in open_ids if identifier not in solvents]:   # a solvent hides no part of itself
            seen = [item["position"] for item in (rows.get(identifier, {}).get("distinct") or {}).get("seen", [])
                    if item.get("kind") in ("HSQC", "HMQC")]
            for signal in hsqc.get(identifier, []):
                if not signal["position"]:
                    continue
                h, c = signal["position"]
                band = next(((position, solvent) for position, solvent in loud if abs(position[0] - h) <= SOLVENT_BAND_PPM), None)
                if band is None or any(abs(h - a) <= SEEN_PPM[0] and abs(c - b) <= SEEN_PPM[1] for a, b in seen):
                    continue
                lines.append(f"{label}: the reaction solvent ({names.get(band[1], band[1])}) raises the map at {band[0][0]:.2f} ppm; "
                             f"the cross-peak of {names.get(identifier, identifier)} predicted at {h:.2f} / {c:.1f} ppm lies there and "
                             "was not seen. Removing the solvent (evaporate the aliquot and take it up in the NMR solvent) is predicted "
                             "to help; more scans are not, because the band grows with the signal.")
                break
    return list(dict.fromkeys(lines))


def lcms_only(store, screen, experiments, candidates, asked, names):
    """A sentence for each listed compound whose mass at least two ions agree on (``lcms.combine`` over the run's
    components) while the NMR calls it Not found, with how little the 1H spectrum could show (``knowns.reach``): on a
    real crude a trace product clear by LC-MS was "Not found" and the advice said nothing at all."""
    from rdkit import Chem
    from rdkit.Chem.Descriptors import ExactMolWt
    from .headless import run_settings
    from .ions import polarity_setting
    from .knowns import reach
    from .lcms import CONTAMINANTS, PROTON, combine
    from .providers import load_settings

    rows = {row["candidate_id"]: row for row in screen.get("results", [])}
    lost = [c for c in candidates if c["id"] in asked and (rows.get(c["id"], {}).get("distinct") or {}).get("status") == "not_found"]
    proton = next((e for e in experiments if e.get("dimension") == 1 and e.get("isotopes") == ["1H"]), None)
    if not lost or proton is None:
        return []
    own = ((store.list("analysis") or [{}])[-1]).get("sample_id")
    settings = run_settings(store, proton.get("sample_id") or own, load_settings(store))
    if not settings or not settings.get("lcms_peaks"):
        return []
    combined = combine([(c["id"], names.get(c["id"], c["id"]), c.get("smiles")) for c in lost], {}, (), float(settings.get("mz_tolerance_da", .3)),
                       settings["lcms_peaks"], polarity_setting(settings))
    limit = reach(store, proton["id"]) or {}
    standard = names.get(limit.get("against"), limit.get("against"))
    places = {}   # isomers seen at one place share a line: the run cannot tell them apart
    for c in lost:
        place = next((item for item in combined["tiers"][c["id"]]["seen"] if item["mass"] and item.get("chosen", True)), None)
        mol = Chem.MolFromSmiles(c.get("smiles") or "")
        if place is None or place["together"] < 2 or mol is None or any(
                abs(ExactMolWt(mol) + PROTON - mz) <= .3 for mz, _, label in CONTAMINANTS if label.endswith("[M+H]+")):
            continue   # the compound is a common contaminant (its own [M+H]+ is one): not worth a measurement
        key = (round(place["retention_time_min"], 2), round(ExactMolWt(mol), 1))
        places.setdefault(key, [place["together"], []])[1].append(names.get(c["id"], c["id"]))
    lines = []
    for (when, mass), (together, named) in places.items():
        text = f"{' or '.join(named)}: seen by LC-MS only ({together} ions agree on M = {mass:.1f}, at {when:.2f} min)."
        if limit.get("least_fraction") is not None:
            crowded = limit.get("crowded") or {}
            text += (f" This tube's ¹H spectrum shows nothing below about {100 * limit['least_fraction']:.2g} % of {standard}"
                     + (f" ({100 * crowded['least_fraction']:.2g} % near the solvent's peaks)" if crowded.get("least_fraction") else "") + ".")
        lines.append(text + " To see it by NMR: remove the solvent, concentrate the sample, or take more scans.")
    return lines


def _formulas(smiles):
    from rdkit import Chem
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula
    molecules = {identifier: Chem.MolFromSmiles(text or "") for identifier, text in smiles.items()}
    return {identifier: CalcMolFormula(mol) for identifier, mol in molecules.items() if mol is not None}


def look_alike(identifier, hsqc):
    """The listed compound whose predicted HSQC signals coincide with most of ``identifier``'s (within the screen's
    ``UNIQUE_UNITS``), when at least ``LOOKALIKE_SHARE`` of them do; else None."""
    units = np.array([PATTERN_UNITS["1H"], PATTERN_UNITS["13C"]], dtype=float)
    own = [np.array(signal["position"], dtype=float) for signal in hsqc.get(identifier, [])]
    best, share = None, 0.
    for other, signals in hsqc.items():
        if other == identifier or not own or not signals:
            continue
        positions = np.array([signal["position"] for signal in signals], dtype=float)
        coinciding = sum(1 for position in own if (np.sqrt((((positions - position) / units) ** 2).sum(axis=1)) <= UNIQUE_UNITS).any())
        if coinciding / len(own) > share:
            best, share = other, coinciding / len(own)
    return best if share >= LOOKALIKE_SHARE else None


def patterns(molecules, sources, have):
    """Every listed compound's predicted signals in each catalogue experiment the sample lacks: ``{kind: {id: signals}}``."""
    return {kind: {identifier: predicted(kind, molecules.get(identifier), source) for identifier, source in sources.items() if source}
            for kind in CATALOGUE if kind not in have}


def recommend(case, predicted_patterns):
    """Every experiment in which a compound of ``case`` gains a signal of its own.

    A signal is a compound's own when no other listed compound, in the case or not, predicts one near it.
    ``predicted_patterns`` is ``patterns(...)``. Listed with the experiment that helps most compounds first, then
    in catalogue order. Empty when no experiment gives any compound of the case an own signal.
    """
    options = []
    for order, (kind, by_compound) in enumerate(predicted_patterns.items()):
        own = {identifier: signals for identifier, signals in own_signals(by_compound, kind).items()
               if identifier in case["compounds"] and signals}
        if own:
            options.append({"experiment": kind, "separates": sorted(own), "leaves": sorted(set(case["compounds"]) - set(own)),
                            "signals": own, "order": order})
    return sorted(options, key=lambda option: (-len(option["separates"]), not _clear(option), option["order"]))


def _clear(option):
    """Whether every compound an option helps gains a signal at least ``CLEAR_UNITS`` from any other compound's: a
    clear separation, not one just past the screen's margin (tarragon's regioisomers: HSQC 2.6, HMBC 8.0 errors)."""
    return all(max(math.inf if signal["margin"] is None else signal["margin"] for signal in signals) >= CLEAR_UNITS
               for signals in option["signals"].values())


def advice(case, options, smiles, names, has_masses, tolerance_da=0.3):
    """Sentences on what, other than an NMR experiment, would help with a case: LC-MS and authentic material."""
    from rdkit import Chem
    from rdkit.Chem.Descriptors import ExactMolWt

    lines = []
    masses = {}
    for identifier in case["compounds"]:
        mol = Chem.MolFromSmiles(smiles.get(identifier) or "")
        if mol is not None:
            masses[identifier] = float(ExactMolWt(mol))
    apart = sorted(identifier for identifier, mass in masses.items()
                   if all(abs(mass - other) > 2 * tolerance_da for key, other in masses.items() if key != identifier))
    if len(masses) > 1 and apart and not has_masses:
        lines.append("LC-MS: " + ", ".join(f"{names.get(i, i)} ({masses[i]:.2f} Da)" for i in apart)
                     + (" differ in mass from each other" if len(apart) == len(masses) else
                        f" differ{'s' if len(apart) == 1 else ''} in mass from the others")
                     + ", so an observed mass would tell them apart. A mass supports a formula, not an isomer.")
    helped = {identifier for option in options for identifier in option["separates"]}
    left = [identifier for identifier in case["compounds"] if identifier not in helped]
    if left:
        lines.append("Authentic material: no experiment here is predicted to give "
                     + ", ".join(names.get(i, i) for i in left) + " a signal of "
                     + ("its" if len(left) == 1 else "their") + " own. Adding a little of the authentic compound to the tube "
                     "and acquiring the ¹H spectrum again would decide: its signals grow if the compound is there.")
    return lines


def delay_advice(tube_amounts):
    """Sentences for tubes whose 1H spectrum was not acquired quantitatively, from the saved amounts record."""
    from .amounts import T1_SLOW_S

    lines = []
    for tube in (tube_amounts or {}).get("tubes", []):
        check = tube.get("quantitative")
        if check and not check["quantitative"] and tube.get("measured"):
            lines.append(f"Amounts in {tube.get('name') or tube['sample_id']}: {check['text']} Acquire the ¹H spectrum again with a "
                         f"relaxation delay of about {5 * T1_SLOW_S:.0f} s (five times a long T1) before comparing integrals.")
    return lines


def _sources(captured):
    """One prediction per compound for building patterns: the one with most nuclei among the acquired spectra's."""
    sources = {}
    for experiment in captured["experiments"]:
        for identifier, source in captured["sources_by_experiment"].get(experiment["id"], {}).items():
            held = len(source.get("bundle", {}).get("resonances", {}))
            if identifier not in sources or held > len(sources[identifier].get("bundle", {}).get("resonances", {})):
                sources[identifier] = source
    return sources


def compute(store, captured, screen):
    """Recommendations for a screen, saved under the screen's key; ``captured`` is ``capture_screen_inputs(store)``."""
    from . import tubes
    from .providers import load_settings

    settings = load_settings(store)
    key = input_hash({"screen": screen["input_hash"], "method": METHOD, "masses": bool(settings.get("observed_mz"))})
    cached = store.list(KIND, input_hash=key)
    if cached:
        return cached[-1]
    included = {c["id"] for c in captured["candidates"] if c.get("included", True)}
    sources = {identifier: source for identifier, source in _sources(captured).items() if identifier in included}
    molecules = {c["id"]: captured["molecules"].get(c.get("molecule_id")) for c in captured["candidates"]}
    smiles = {c["id"]: c.get("smiles") for c in captured["candidates"]}
    names = {c["id"]: c.get("name") or c["id"] for c in captured["candidates"]}
    shared = {name for name in names.values() if list(names.values()).count(name) > 1}
    # Two listed compounds can carry one name (two positions of "Ring nitration"): the structure tells them apart.
    names = {identifier: f"{name} ({smiles[identifier]})" if name in shared and smiles.get(identifier) else name
             for identifier, name in names.items()}
    have = acquired(captured["experiments"])
    predicted_patterns = patterns(molecules, sources, have)
    found = []
    hsqc = {identifier: predicted("HSQC", molecules.get(identifier), source) for identifier, source in sources.items()}
    asked = included - reagent_ions(captured["candidates"])   # a reagent's ion is never the question
    for case in cases([row for row in screen.get("results", []) if row["candidate_id"] in asked], hsqc, _formulas(smiles)):
        options = recommend(case, predicted_patterns)
        found.append(dict(case, options=options, advice=advice(
            case, options, smiles, names, bool(settings.get("observed_mz")), float(settings.get("mz_tolerance_da", .3)))))
    solvents = [c["id"] for c in captured["candidates"] if "solvent" in (c.get("source") or "").lower() and c["id"] in included]
    seen_by_lcms = lcms_only(store, screen, captured["experiments"], captured["candidates"], asked, names)
    open_ids = sorted({identifier for case in found for identifier in case["compounds"]})
    record = {"id": KIND + "-" + key, "input_hash": key, "method": METHOD, "screen_id": screen["id"], "have": sorted(have),
              "names": names, "cases": found, "created_at": timestamp(),
              "quality": sample_quality(store, screen, captured["experiments"], open_ids, hsqc, solvents, names, bool(seen_by_lcms))
              + seen_by_lcms,
              "acquisition": delay_advice(tubes.current(store))}
    with store.transaction():
        store.put(KIND, record)
    return record


def current(store, screen):
    """The saved recommendations for a screen, or None; never computes (reports read, they do not refit)."""
    from .providers import load_settings

    if not screen or not screen.get("input_hash"):
        return None
    key = input_hash({"screen": screen["input_hash"], "method": METHOD, "masses": bool(load_settings(store).get("observed_mz"))})
    cached = store.list(KIND, input_hash=key)
    return cached[-1] if cached else None


def _place(kind, position):
    carbon = {"HSQC": [False, True], "HMBC": [False, True], "13C": [True]}.get(kind, [False, False])
    return " / ".join(f"{value:.1f}" if is_carbon else f"{value:.2f}" for value, is_carbon in zip(position, carbon))


def option_text(option, names):
    """(headline, one sentence per compound) for one experiment of a case."""
    kind, entry = option["experiment"], CATALOGUE[option["experiment"]]
    total = len(option["separates"]) + len(option["leaves"])
    head = (f"{entry['name']} ({entry['time']}): predicted to help with "
            + (f"{len(option['separates'])} of {total} compounds" if total > 1 else "this compound"))
    lines = []
    for identifier in option["separates"]:
        signal = option["signals"][identifier][0]
        name = names.get(identifier, identifier)
        if not signal["position"]:
            lines.append(f"{name} is the only one with this nucleus ({signal['what']}).")
            continue
        sentence = f"{name}: {signal['what']} predicted at {_place(kind, signal['position'])} ppm"
        nearest = signal.get("nearest")
        if nearest:
            sentence += (f"; the nearest predicted signal of another compound is {names.get(nearest['compound'], nearest['compound'])}'s "
                         f"{nearest['what']} at {_place(kind, nearest['position'])} ppm, {signal['margin']:.1f} prediction errors away.")
        else:
            sentence += "; no other listed compound predicts a signal in this spectrum."
        lines.append(sentence)
    if option["leaves"]:
        lines.append("No signal of their own there: " + ", ".join(names.get(i, i) for i in option["leaves"]) + ".")
    return head, lines


def case_text(case, names):
    """What is open, in one sentence."""
    listed = ", ".join(names.get(identifier, identifier) for identifier in case["compounds"])
    if not case.get("options"):
        return f"{listed} {case['reason']}. No further NMR experiment in this solvent is predicted to help: the predicted signals differ " \
               "from the other listed compounds' by less than the prediction error in every experiment considered."
    return f"{listed} {case['reason']}."


def report_html(record, link=False):
    """Recommendations as HTML for the report and the panel; ``link`` adds ``next:<case index>`` anchors for the panel."""
    if not record or not (record["cases"] or record["acquisition"] or record.get("quality")):
        return ""
    names = record["names"]
    html = ["<p>Each experiment below is <b>predicted to help</b>, from predicted shifts alone; none is certain to. "
            "Where a kind of recommendation was checked, what it was checked on is stated with it.</p>"]
    if record.get("quality"):   # the sample first: a weak map or a solvent band hides what no further experiment would show
        html.append("<h3>The sample first</h3>" + "".join(f"<p>{escape(line)}</p>" for line in record["quality"]))
    for index, case in enumerate(record["cases"]):
        html.append(f"<h3>{escape(case_text(case, names))}</h3>")
        options = case.get("options", [])
        for option in options[:1]:   # the one measurement that helps most; the others are named after it
            head, lines = option_text(option, names)
            checked = CATALOGUE[option["experiment"]]["checked"]
            html.append(f"<p><b>{escape(head)}</b></p><ul>" + "".join(f"<li>{escape(line)}</li>" for line in lines) + "</ul>"
                        + (f"<p><i>{escape(checked)}</i></p>" if checked else ""))
        if len(options) > 1:
            html.append("<p>Also predicted to help, less: "
                        + escape(", ".join(CATALOGUE[option["experiment"]]["name"] for option in options[1:])) + ".</p>")
        html += [f"<p>{escape(line)}</p>" for line in case.get("advice", [])]
        if link:
            html.append(f"<p><a href='next:{index}'>NMR solvents predicted to pull their ¹H signals apart…</a></p>")
    html += [f"<p>{escape(line)}</p>" for line in record["acquisition"]]
    return "".join(html)


def candidate_text(record, candidate_id):
    """One line for a compound's details: the experiments predicted to help with it, or that none is."""
    for case in (record or {}).get("cases", []):
        if candidate_id in case["compounds"]:
            helping = [CATALOGUE[option["experiment"]]["name"] for option in case.get("options", []) if candidate_id in option["separates"]]
            return ("Predicted to help: " + ", ".join(helping) + ". See What to run next." if helping else
                    "No further NMR experiment is predicted to give it a signal of its own. See What to run next.")
    return ""


def solvent_name(solvent):
    return SOLVENT_NAMES.get(solvent, solvent)


def proton_signals(molecule, source):
    """A compound's predicted 1H signals on carbon: ``[{"ppm", "what", "parents"}]``."""
    from .joint_fit import proton_groups

    mol = _mol(molecule)
    if mol is None or not source:
        return []
    labile = [atom_id for atom, atom_id in zip(mol.GetAtoms(), molecule.get("atom_ids", [])) if atom.GetAtomicNum() in (7, 8, 16)]
    environments = _carbon_environments(molecule)
    signals = []
    for group in proton_groups(source.get("bundle", {}).get("resonances", {}).get("1H", []), labile_parents=labile):
        parents = sorted({atom_id.split(":")[0] for atom_id in group["atom_ids"]})
        signals.append({"ppm": group["ppm"], "parents": parents, "what": environments.get(parents[0], "H") if parents else "H"})
    return signals


def _listed_smiles(store):
    return {c["id"]: c["smiles"] for c in store.list("candidate") if c.get("included", True) and c.get("smiles")}


def _shifts_key(smiles, solvents, runtime):
    return input_hash({"method": SHIFTS_METHOD, "smiles": sorted(smiles.items()), "solvents": sorted(solvents), "runtime": runtime})


def solvent_shifts(store, solvents, predict_many, runtime, progress=None):
    """Every listed compound's 1H shift centres in each of ``solvents``, one request per solvent; saved and reused.

    ``predict_many(smiles, solvent)`` is `adapters.csp5.LocalCSP5Adapter.predict_many`; ``runtime`` identifies its model
    files. The sample's own solvent is predicted the same way as the others, so that two solvents differ by the
    solvent model alone and not by how the structure's shape was made. These are shift centres for comparing
    solvents, not the checked predictions the ranking uses. ``progress`` is called with a sentence before each solvent.
    The record: ``{"molecules": {id: molecule}, "sources": {solvent: {id: source}}, "failed": {solvent: {id: reason}}}``.
    """
    smiles = _listed_smiles(store)
    key = _shifts_key(smiles, solvents, runtime)
    cached = store.list(SHIFTS_KIND, input_hash=key)
    if cached:
        return cached[-1]
    molecules, sources, failed, models = {}, {}, {}, {}
    for index, solvent in enumerate(solvents):
        if progress:
            progress(f"Predicting the listed compounds in {solvent_name(solvent)} ({index + 1} of {len(solvents)} solvents)")
        answer = predict_many(list(dict.fromkeys(smiles.values())), solvent)
        models[solvent] = answer.get("model")
        for identifier, text in smiles.items():
            entry = answer["predicted"].get(text)
            if entry is None:
                failed.setdefault(solvent, {})[identifier] = answer["failed"].get(text, "No prediction was returned.")
            elif molecules.setdefault(identifier, entry["molecule"])["atom_ids"] != entry["molecule"]["atom_ids"]:
                failed.setdefault(solvent, {})[identifier] = "The atoms came back in another order than in the first solvent."
            else:
                sources.setdefault(solvent, {})[identifier] = {
                    "id": entry["source"]["id"], "bundle": {"resonances": {"1H": entry["source"]["bundle"]["resonances"]["1H"]}}}
    record = {"id": SHIFTS_KIND + "-" + key, "input_hash": key, "method": SHIFTS_METHOD, "solvents": list(solvents),
              "molecules": molecules, "sources": sources, "failed": failed, "models": models, "created_at": timestamp()}
    with store.transaction():
        store.put(SHIFTS_KIND, record)
    return record


def solvent_listing(case, molecules, by_solvent, sample_solvent):
    """The solvents in which a 1H signal of a case compound is predicted clear of every other listed compound's.

    ``by_solvent`` and ``molecules`` are the ``sources`` and ``molecules`` of ``solvent_shifts(...)``. A signal is clear when no other compound's predicted 1H signal lies
    within ``SOLVENT_CLEAR_PPM``. A solvent is listed for a compound's signal only when the same hydrogens are not
    clear in the sample's solvent. Returns ``[{"solvent", "signals": {id: [{"ppm", "what", "gap", "now_ppm", "now_gap",
    "now_with": {"compound", "what", "ppm"}}]}, "not_predicted": [ids]}]``, the solvent that helps most compounds first:
    ``now_with`` is the other compound's signal that lies nearest in the sample's solvent. Compounds without a
    prediction in a solvent cannot be compared there and are named in ``not_predicted``.
    """
    def gaps(solvent):
        signals = {identifier: proton_signals(molecules.get(identifier), source) for identifier, source in by_solvent.get(solvent, {}).items()}
        result = {}
        for identifier in case["compounds"]:
            others = [(other, key) for key, values in signals.items() if key != identifier for other in values]
            for signal in signals.get(identifier, []):
                nearest, owner = min(others, key=lambda item: abs(signal["ppm"] - item[0]["ppm"]), default=(None, None))
                gap = math.inf if nearest is None else abs(signal["ppm"] - nearest["ppm"])
                for parent in signal["parents"]:
                    result[(identifier, parent)] = (gap, signal, nearest and {"compound": owner, "what": nearest["what"], "ppm": nearest["ppm"]})
        return result

    now = gaps(sample_solvent)
    listed = []
    everyone = set(by_solvent.get(sample_solvent, {}))
    for solvent in sorted(set(by_solvent) - {sample_solvent}):
        helped = {}
        for (identifier, parent), (gap, signal, _) in gaps(solvent).items():
            now_gap, now_signal, now_with = now.get((identifier, parent), (math.inf, None, None))
            if gap >= SOLVENT_CLEAR_PPM > now_gap and not any(entry["ppm"] == signal["ppm"] for entry in helped.get(identifier, [])):
                helped.setdefault(identifier, []).append({
                    "ppm": signal["ppm"], "what": signal["what"], "gap": None if math.isinf(gap) else gap,
                    "now_ppm": now_signal["ppm"], "now_gap": now_gap, "now_with": now_with})
        if helped:
            listed.append({"solvent": solvent, "signals": helped, "not_predicted": sorted(everyone - set(by_solvent[solvent]))})
    return sorted(listed, key=lambda entry: (-len(entry["signals"]), entry["solvent"]))


def installed_solvents():
    """(the solvents whose CSP5 proton model is installed, chloroform first, as the app names them; what identifies
    the model files), or ([], None) without them."""
    from .adapters.csp5 import SOLVENT_MODELS, csp5_runtime_status

    config = csp5_runtime_status().get("config")
    if not config:
        return [], None
    first = {}
    for solvent, model in SOLVENT_MODELS.items():   # several names map to one model: keep the first
        first.setdefault(model, solvent)
    return ["chloroform"] + [solvent for model, solvent in first.items() if model in config["solvent_model_sha256"]], input_hash(config)


def poorly_dissolved(smiles):
    """The NMR solvents (as ``processing.normalize_solvent`` names them) to leave out for a compound, each with the
    reason as the end of a sentence about it: a polar compound not in the nonpolar solvents, a lipophilic one not in D2O, one with an
    acetal or glycosidic bond not in TFA-d, which would cleave it."""
    from rdkit import Chem
    from rdkit.Chem import Crippen, Lipinski
    mol = Chem.MolFromSmiles(smiles or "")
    if mol is None:
        return {}
    logp, donors = Crippen.MolLogP(mol), Lipinski.NumHDonors(mol)
    found = {}
    if logp < POLAR_LOGP or donors >= POLAR_DONORS:
        found.update(dict.fromkeys(NONPOLAR_SOLVENTS, f"is polar (logP {logp:.1f}, {donors} OH/NH) and would dissolve poorly"))
    if logp > LIPOPHILIC_LOGP and donors < LIPOPHILIC_DONORS:
        found["water"] = f"is lipophilic (logP {logp:.1f}) and would dissolve poorly"
    if mol.HasSubstructMatch(Chem.MolFromSmarts("[CX4]([OX2])[OX2]")):   # an acetal, ketal or glycosidic carbon
        found["tfad"] = "has an acetal or glycosidic bond, which the acid would cleave"
    return found


def left_out(case, smiles, names, solvents):
    """The sentence naming the ``solvents`` left out of a case's solvent advice, and why; "" when none is."""
    reasons = {}
    for identifier in case["compounds"]:
        for solvent, reason in poorly_dissolved(smiles.get(identifier)).items():
            if solvent in solvents:
                reasons.setdefault((names.get(identifier, identifier), reason), []).append(solvent_name(solvent))
    return "; ".join(f"{', '.join(dict.fromkeys(solvent_list))} left out: {name} {reason}"
                     for (name, reason), solvent_list in reasons.items()) + ("." if reasons else "")


def solvent_lines(entry, names):
    """One sentence per signal for one listed solvent (an entry of ``solvent_listing``): where the signal is predicted
    now, what it lies beside, and where it is predicted in that solvent."""
    lines = []
    for identifier, signals in entry["signals"].items():
        together = {}   # hydrogens that are one signal now may be predicted as two here: one line for them
        for signal in signals:
            together.setdefault(signal["now_ppm"], []).append(signal)
        for now_ppm, parts in together.items():
            gaps = [part["gap"] for part in parts if part["gap"] is not None]
            clear = ("no other predicted signal nearby" if not gaps else
                     f"{'at least ' if len(parts) > 1 else ''}{min(gaps):.2f} ppm clear of the nearest other signal")
            other = parts[0]["now_with"]
            lines.append(f"{names.get(identifier, identifier)}: {parts[0]['what']} H, now predicted at "
                         f"{now_ppm:.2f} ppm, {parts[0]['now_gap']:.2f} ppm from {names.get(other['compound'], other['compound'])}'s "
                         f"{other['what']} H ({other['ppm']:.2f} ppm). Here predicted at "
                         f"{' and '.join(format(part['ppm'], '.2f') for part in parts)} ppm, {clear}.")
    return lines


def steps(store, screen, spectra, measured, timepoint_id) -> list[dict]:
    """The advice rows of ``Session.next_steps`` (their keys are explained there) from one timepoint's comparison,
    its spectra (records) and its measured amounts (``tubes`` entries). Reads the store only, so it may run on a
    worker thread or in a batch."""
    from .headless import SOLVENT_ADVICE
    from .processing import normalize_solvent
    record = current(store, screen) if screen else None
    if record is None:
        return []
    names = record["names"]

    def row(kind, run, sentence, case=None, **more):
        still_open = (", ".join(names.get(identifier, identifier) for identifier in case["compounds"]) + f" {case['reason']}."
                      if case else "")
        return {"kind": kind, "run": run, "sentence": sentence, "details": [], "open": still_open,
                "open_ids": list(case["compounds"]) if case else [], "compound_ids": [], "signals": [], "time": "",
                "checked": "", "timepoint_id": timepoint_id, "stale": screen["stale"], **more}

    def peak(position):
        return None if not position else {"ppm": float(position[0]), "ppm2": float(position[1]) if len(position) > 1 else None}

    shifts = None
    for pointer in store.list(SOLVENT_ADVICE, id="last"):
        shifts = (store.list(SHIFTS_KIND, id=pointer["shifts_id"]) or [None])[-1]
    if shifts and set(shifts["molecules"]) | {key for failed in shifts["failed"].values() for key in failed} != set(_listed_smiles(store)):
        shifts = None   # predicted for another list (they are predicted on demand): a solvent "clear of the others" would ignore some
    chosen = next((item for item in spectra if item["isotopes"] == ["1H"]), spectra[0] if spectra else {})
    sample = normalize_solvent(chosen.get("solvent"))
    smiles = {candidate["id"]: candidate.get("smiles") for candidate in store.list("candidate")}
    rows = [row("sample", "The sample first", line) for line in record.get("quality", [])]   # before any further experiment
    for case in record["cases"]:
        options = case.get("options", [])
        for rank, option in enumerate(options):   # every experiment, the one that helps most marked "best" (the report leads with it)
            head, lines = option_text(option, names)
            entry = CATALOGUE[option["experiment"]]
            rows.append(row("experiment", entry["name"], head + ".", case, details=lines, time=entry["time"], best=rank == 0,
                            checked=entry["checked"], compound_ids=list(option["separates"]),
                            signals=[{"candidate_id": identifier, "what": signal["what"], "peak": peak(signal["position"]),
                                      "margin": signal.get("margin"), "nearest": None if not signal.get("nearest") else {
                                          "candidate_id": signal["nearest"]["compound"], "what": signal["nearest"]["what"],
                                          "peak": peak(signal["nearest"]["position"])}}
                                     for identifier, signals in option["signals"].items() for signal in signals]))
        if not options:
            rows.append(row("none", "", case_text(case, names), case))
        if shifts and sample in shifts["sources"]:
            listing = solvent_listing(case, shifts["molecules"], shifts["sources"], sample)
            poor = {solvent for identifier in case["compounds"] for solvent in poorly_dissolved(smiles.get(identifier))} - {sample}
            dropped = [entry["solvent"] for entry in listing if entry["solvent"] in poor]
            listing = [entry for entry in listing if entry["solvent"] not in poor]
            for entry in listing:
                helped = list(entry["signals"])
                rows.append(row(
                    "solvent", solvent_name(entry["solvent"]),
                    f"{solvent_name(entry['solvent'])}: predicted to pull a ¹H signal of "
                    f"{len(helped)} of {len(case['compounds'])} compound{'' if len(case['compounds']) == 1 else 's'} clear of the others.",
                    case, details=solvent_lines(entry, names), checked=SOLVENT_CHECKED,
                    compound_ids=helped, signals=[{"candidate_id": identifier, "what": signal["what"],
                                                   "peak": {"ppm": float(signal["ppm"]), "ppm2": None}, "gap": signal["gap"],
                                                   "now": {"ppm": float(signal["now_ppm"]), "gap": signal["now_gap"],
                                                           "with": None if not signal.get("now_with") else {
                                                               "candidate_id": signal["now_with"]["compound"],
                                                               "what": signal["now_with"]["what"], "ppm": float(signal["now_with"]["ppm"])}}}
                                                  for identifier, signals in entry["signals"].items() for signal in signals]))
            if not listing:
                rows.append(row("solvent", "", NO_SOLVENT, case, checked=SOLVENT_CHECKED))
            if dropped:   # a solvent predicted to help, but one the compounds would not dissolve in: said, with why
                rows.append(row("solvent", "", left_out(case, smiles, names, dropped), case, checked=SOLUBILITY_CHECKED))
        for line in case.get("advice", []):
            run, _, sentence = line.partition(": ")
            rows.append(row("other", run, sentence, case))
    rows += [row("acquisition", "¹H with a longer relaxation delay", line)
             for line in delay_advice({"tubes": measured})]
    return rows
