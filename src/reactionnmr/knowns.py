"""What the compounds known to be in the tube account for, before anything is compared or asked of a model.

On a batch of real crudes, most of the "unexplained" signals
sent to the consultation were the reaction solvent, the internal standard, the NMR solvent, water and side lines of
the tallest peaks. Three causes, each answered here:

- **Every solute reads offset, by a different amount in each tube** (a crude with much DMA left in CDCl3 read 0.035
  to 0.10 ppm low, and the residual CHCl3 moves with the DMA). ``reference`` finds each spectrum's offset from
  compounds known to be there, in this order: TMS where processing referenced a 1H spectrum on it, the internal
  standard, the reaction solvent, the residual NMR solvent.
- **Solvents and standards were matched against predicted shifts.** ``measured_lines`` gives their measured shifts
  (Fulmer et al. 2010 for solvents and residues, ``STANDARDS`` below for internal standards).
- **Side lines of the tallest peaks were taken for compounds.** ``explained`` lists every picked signal a known
  accounts for: a known's own line, the NMR solvent's lines, water, ¹³C satellites (±J/2 beside a peak, about 0.55 %
  of it each) and the wings of a peak a hundred times its neighbours.

Nothing here changes a result word: the comparison and the consultation decide whether to read these lists.
"""
from __future__ import annotations

import re

import numpy as np

from functools import lru_cache

from .detection_reach import reach  # noqa: F401  (knowns.reach: the smallest amount each spectrum could show)

# Internal standards' measured shifts, by canonical SMILES, solvent -> lines. Only lines with a source are used to
# reference a spectrum ("anchor": True); the others only say which picked signal is the standard's.
STANDARDS = {
    "Cc1cc(C)cc(C)c1": {
        "name": "mesitylene",
        "1H": {"chloroform": [(6.78, "ArH", True), (2.26, "CH3", True)]},   # ChemicalBook, CAS 108-67-8, CDCl3, 90 MHz
        "13C": {"chloroform": [(137.7, "C", False), (127.0, "CH", False), (21.1, "CH3", False)]},   # typical values, not checked against a source
        "pairs": {"chloroform": [(6.78, 127.0), (2.26, 21.1)]},
    },
    # 1H in CDCl3 from ChemicalBook peak lists (89.56 or 300 MHz, SDBS-derived; the AK Hintermann qNMR list, TUM v1.7,
    # agrees within 0.01 ppm); 13C only where a checked source gives it. Looked up 2026-11-23.
    "COc1cc(OC)cc(OC)c1": {"name": "1,3,5-trimethoxybenzene", "1H": {"chloroform": [(6.08, "ArH", True), (3.75, "OCH3", True)]},
                           "13C": {}, "pairs": {}},   # ChemicalBook 621-23-8
    "BrCBr": {"name": "dibromomethane", "1H": {"chloroform": [(4.95, "CH2", True)]}, "13C": {}, "pairs": {}},   # ChemicalBook 74-95-3
    "COc1ccc(OC)cc1": {"name": "1,4-dimethoxybenzene", "1H": {"chloroform": [(6.83, "ArH", True), (3.75, "OCH3", True)]},
                       "13C": {}, "pairs": {}},   # ChemicalBook 150-78-7
    "O=[N+]([O-])c1ccc([N+](=O)[O-])cc1": {"name": "1,4-dinitrobenzene", "1H": {"chloroform": [(8.46, "ArH", True)]},
                                           "13C": {}, "pairs": {}},   # ChemicalBook 100-25-4
    "Cc1cc(C)c(C)cc1C": {"name": "durene", "1H": {"chloroform": [(6.89, "ArH", True), (2.18, "CH3", True)]},
                         "13C": {}, "pairs": {}},   # ChemicalBook 95-93-2
    "Cc1c(C)c(C)c(C)c(C)c1C": {"name": "hexamethylbenzene", "1H": {"chloroform": [(2.24, "CH3", True)], "dimethylsulfoxide": [(2.14, "CH3", True)]},
                               "13C": {"chloroform": [(132.21, "C", True), (16.98, "CH3", True)],
                                       "dimethylsulfoxide": [(131.10, "C", True), (16.60, "CH3", True)]},
                               "pairs": {"chloroform": [(2.24, 16.98)], "dimethylsulfoxide": [(2.14, 16.60)]}},   # Fulmer 2010, doi:10.1021/om100106e
    "CC(C)(C)c1ccc(C(C)(C)C)cc1": {"name": "1,4-di-tert-butylbenzene", "1H": {"chloroform": [(7.32, "ArH", True), (1.31, "C(CH3)3", True)]},
                                   "13C": {}, "pairs": {}},   # ChemicalBook 1012-72-2
}

SEARCH_PPM = {"1H": 0.15, "13C": 1.5}     # how far from a measured line its peak is looked for before referencing
AGREE_PPM = {"1H": 0.02, "13C": 0.3}      # an anchor's lines must give offsets this close to one another
FEWEST_ANCHOR_LINES = 2                   # lines that must agree before a compound sets an offset (one line fits by chance)
CHOICES = 3                               # picked peaks tried for each anchor line, tallest first
HEIGHT_RATIO = 2.                         # an internal standard's chosen lines stand in the ratio of their hydrogens within
                                          # this factor (singlets of one compound; relaxation and width move it a little)
MOST_AFTER_SOLVENT = {"1H": .1, "13C": 1.}   # a known's move beyond this on a spectrum referenced on its residual solvent
                                          # line is refused: the first pass cannot have missed that much
MATCH_PPM = {"1H": 0.03, "13C": 0.4}      # after referencing, a picked line this close to a known's line is that known's
WATER_PPM = 0.15                          # water moves with what it is hydrogen bonded to
# In a medium rich in a hydrogen-bond acceptor (DMA, DMSO) water is a broad singlet far from its table shift, moving
# from tube to tube with the medium's share (2.39 to 2.58 ppm in one screen's CDCl3 vials with DMA, 1.56 in the table).
WATER_ACCEPTORS = ("[CX3](=O)[NX3]", "[SX3]=O", "P(=O)N")   # amides, sulfoxides, phosphoramides
WATER_HIGH_PPM = 4.0                      # it is looked for from the table's shift up to here
WATER_HZ = (8., 60.)                      # its width at half height (9.5-28 Hz; a methyl singlet in those tubes 6.2 at most,
                                          # a 13C satellite 5.2, the medium's pedestal 136-176)
WATER_SNR = 20.                           # and it stands this many times over the noise
WATER_NEAR_PPM = 0.03                     # no HSQC cross-peak this close to it in 1H: no carbon carries it
WATER_SATELLITE_J = (120., 145.)          # nor a medium line's 13C satellite (half this one-bond J away): DMA's acetyl's
                                          # lower one, 67 Hz below it at 400 MHz, is 8 Hz wide like a sharp water
SATELLITE_HZ = (50.0, 95.0)               # half of a one-bond C-H coupling (100-190 Hz): where a 13C satellite stands
SATELLITE_SHARE = (0.002, 0.012)          # its height against the parent's (0.55 % expected; lineshape and S/N spread it)
SATELLITE_PAIR_HZ = 3.0                   # the two satellites of one peak stand this evenly about it
WING_HZ = 50.0                            # a 1H wing stands this close beside a peak (the foot of its lineshape)...
WING_PPM = {"13C": 0.3}                   # ...a 13C one this close...
WING_SHARE = 0.01                         # ...and is under 1 % of its height
PARTNER_PPM = 0.015                       # a 1H line with a COSY or HSQC cross-peak this close is a compound's, never a wing
SOLVENT_F1_PPM = 0.4                      # an HSQC cross-peak this close in 13C to a reaction solvent's cross-peak...
SOLVENT_SHARE = 0.05                      # ...and under 5 % of it is its artifact, unless a listed compound predicts one there
NMR_SOLVENT, WATER = "nmr solvent", "water"
# a solvent's own 1H moves with its share of the medium (CH3CN at 1.927 / 1.83 in a nitrosation crude, 2.10 / 1.89 in the
# CDCl3 table): its cross-peaks are searched as far as conditioning searches its lines; its carbons move far less
SOLVENT_SEARCH_PPM = {"1H": .3, "13C": SEARCH_PPM["13C"]}
UNVERIFIED = "unverified solvent"   # a reaction solvent the tube's data do not verify (``_solvent_state``): it explains its
                                    # lines but anchors no scale
METHOD = "knowns-v2"   # v2: the residual NMR solvent anchors on the line the spectrum was referenced on; water is one line
# A reaction solvent with one line anchors the reference on it alone only when that line does not move with what is
# dissolved: CH2Cl2 does; CH3CN does not (1.97 ppm in CDCl3 with 10 % CH3CN, 2.19 in a column fraction, 2.10 in the
# table), and anchoring on it moved a whole spectrum by 0.055 ppm (a column fraction).
INERT_ANCHORS = ("dichloromethane",)
# Small molecules that sit beside a solvent line and move with the medium (acetic acid 2.03 ppm in CDCl3 with CH3CN,
# 2.10 in the table): a residual 1H line this close to one of their lines is theirs when a 2D cross-peak at that 1H
# shift shows one of their carbons (the maps are tested before such a molecule is said to be absent).
SMALL_MOLECULES = (("CC(=O)O", "acetic acid"), ("CC(C)=O", "acetone"), ("CO", "methanol"), ("CC(C)O", "isopropanol"))
# Without a 2D map, a one-line compound of the table (one kind of hydrogen) is named by its line alone in a plain medium
# (``conditioning.mixed_medium`` false): a singlet at its measured shift, narrow, tall, with its 13C satellites at its own
# one-bond J (acetone at 2.168 in a crude, 0.4 Hz wide, 26000 times the noise, satellites 127 Hz apart; diacetone
# alcohol's singlets 0.006 and 0.004 ppm from acetone's and DMSO's places were 1.3 and 1.0 H). It is then listed and
# compared like any compound; nothing confirms it but that line.
ONE_LINE = (("CC(C)=O", "acetone", 127.), ("CC#N", "acetonitrile", 136.), ("ClCCl", "dichloromethane", 178.),
            ("CS(C)=O", "DMSO", 138.), ("c1ccccc1", "benzene", 158.))   # SMILES, name, one-bond C-H J (Hz)
ONE_LINE_PPM, ONE_LINE_HZ, ONE_LINE_SNR = .03, 2., 1000.   # from its table shift; widest (0.4-1.5 Hz seen); least height
ONE_LINE_SATELLITE = (3., .002, .011)   # a 13C satellite within 3 Hz of +-J/2 at 0.2-1.1 % of the line (0.55 % expected; at
                                        # 1000 times the noise it stands about 5 times over it, so an empty place counts against)
DOUBLET_SEPTET = {"CC(C)O"}               # named by its isopropyl group (``_doublet_septet``), not by a methyl singlet
ISOPROPYL_HZ, LINE_HZ = (5.5, 7.0), 1.    # the group's 3J (6.2 Hz in a crude in CDCl3); its lines lie one J apart within LINE_HZ
SEPTET_FEWEST = 2                         # the septet's lines one or two J from its centre that must be picked (a crude's
                                          # +J line was picked 4.4 Hz off, merged with the next)
FOOT_STEP_PPM = 0.004                     # a medium line's foot is listed as positions this far apart
SMALL_PPM = 0.2                           # 1H: how far the line may sit from the table's (acetic acid 1.96 in a CH3CN-rich tube, 2.10 in
                                          # the CDCl3 table); the cross-peak it needs keeps this wide window specific
SINGLET_HZ, SINGLET_SHARE = (3., 9.), .3   # a small molecule's methyl is a singlet: no peak of this share of it this far away
SMALL_CROSS_PPM = (0.03, 2.0, 4.0)        # the cross-peak: within this of the 1H line, of the C-H carbon (HSQC), of another carbon (HMBC)


def _canonical(smiles):
    from rdkit import Chem
    molecule = Chem.MolFromSmiles(smiles or "")
    return Chem.MolToSmiles(molecule) if molecule is not None else None


@lru_cache(maxsize=256)
def measured_lines(smiles: str, solvent: str) -> dict | None:
    """A compound's measured shifts in an NMR solvent (``processing.normalize_solvent`` name), or None when no table
    holds it: ``{"name", "1H": [(ppm, environment, anchor)], "13C": [...], "pairs": [(1H, 13C)]}``."""
    from . import common_impurities
    key = _canonical(smiles)
    if key in STANDARDS:
        entry = STANDARDS[key]
        return {"name": entry["name"], **{part: list(entry[part].get(solvent, [])) for part in ("1H", "13C", "pairs")}}
    name = common_impurities.name_of(smiles)
    compound = next((item for item in common_impurities.library()["compounds"] if item["name"] == name), None) if name else None
    if compound is None:
        return None
    protons = [(sum(signal["regions_ppm"][solvent]) / 2, signal["environment"], True) for signal in compound["signals"]
               if (signal["regions_ppm"].get(solvent))]
    carbons = [(carbon["shifts_ppm"][solvent], carbon["environment"], True) for carbon in compound.get("carbons", [])
               if carbon["shifts_ppm"].get(solvent) is not None]
    pairs, _ = common_impurities.measured(compound, solvent)
    if not protons and not carbons:
        return None
    return {"name": name, "1H": protons, "13C": carbons, "pairs": [tuple(pair) for pair in pairs]}


def tube_knowns(store) -> dict:
    """The compounds known to be in every tube of the experiment, by canonical SMILES: ``{"standards", "solvents",
    "scheme"}``, the internal standard (chosen in the settings, or a listed compound on the app's list of standards),
    the reaction solvents of the scheme and what else the scheme draws (``evidence.origin``). Only the standards and
    solvents are compared through their measured shifts (``with_measured``)."""
    from .providers import load_settings
    from .reaction_candidates import INTERNAL_STANDARDS
    listed = {_canonical(item["smiles"]) for item in store.list("candidate") if item.get("included", True) and item.get("smiles")}
    standard = (load_settings(store).get("internal_standard") or {}).get("smiles")
    standards = [_canonical(standard)] if standard else []
    standards += [key for key in (_canonical(smiles) for _, smiles in INTERNAL_STANDARDS) if key in listed and key not in standards]
    reaction = (store.list("reaction") or [{}])[-1]
    return {"standards": standards, "solvents": [key for key in (_canonical(smiles) for smiles in reaction.get("solvents") or []) if key],
            "scheme": [key for field in ("reactants", "reagents", "products")
                       for key in (_canonical(smiles) for smiles in reaction.get(field) or []) if key]}


BACKGROUND = ("nmr solvent", "reaction solvent", "residue", "water", "grease", "standard")   # ``candidate["background"]``
KNOWN_ONLY = ("nmr solvent", "water", "grease")   # rows for what the knowns name: listed, never predicted or compared
# Grease has no one structure: its row is drawn as a representative (for the drawing only) and named by the table's
# regions. Hydrocarbon grease: the tallest line at its CH2 place a broad singlet or narrow envelope (4.3-4.8 Hz at 400
# MHz in two crudes, with HSQC 1.24 / 29.6; the sharp 1.25 singlets of diacetone alcohol and ethyl acetate's triplet were
# 0.9-1.2 Hz), a line in its CH3 region, the CH2 at least three times the CH3 in area (a long chain; 7-8 in those
# crudes) and, with an HSQC, the carbons near 29.7 and 14.1. Silicone grease: a narrow singlet at its place, with an
# HSQC its carbon near 1.0. A sharp 1.25 singlet with a 0.80-0.93 multiplet can be a small compound's gem-dimethyl
# (diacetone alcohol in a crude), so it is not grease by this rule and stays open.
GREASE = (("H grease", "Long-chain hydrocarbon (grease), drawn as eicosane", "CCCCCCCCCCCCCCCCCCCC"),
          ("silicone grease", "Silicone grease, drawn as a short polydimethylsiloxane", "C[Si](C)(C)O[Si](C)(C)O[Si](C)(C)C"))
GREASE_HZ, SILICONE_HZ, GREASE_RATIO, GREASE_SNR = (3., 20.), 5., 3., 20.
GREASE_CARBONS, GREASE_C_PPM = {"CH2": 29.7, "CH3": 14.1, "silicone": 1.0}, 1.5
# A listed compound that is the tube's background, not the reaction's material: the structure bank filters these with
# one chip, and the story, the main compound, the unit of the amounts and the candidate pool leave them out (the
# internal standard stays the unit: it is marked so that the rest can skip it).


def background(candidate, in_tube) -> str | None:
    """What of the tube's background a listed compound is (``BACKGROUND``), or None for the reaction's own: the internal
    standard, a reaction solvent of the scheme, a residue (the residue table's, a small molecule the knowns named, the
    checklist's work-up residue), or a row the knowns added for a line they name (NMR solvent, water, grease: kept)."""
    key = _canonical(candidate.get("smiles"))
    source = str(candidate.get("source") or "")
    if candidate.get("background") in ("nmr solvent", "water", "grease"):
        return candidate["background"]
    if key and key in set(in_tube["standards"]):
        return "standard"
    if key and key in set(in_tube["solvents"]):
        return "reaction solvent"
    if source.startswith("Residue table") or source.endswith("Possible workup residue"):
        return "residue"
    return None


def mark_background(store) -> int:
    """Write ``background`` on every listed compound (``background``), removing it where it no longer holds; returns
    how many records changed."""
    in_tube = tube_knowns(store)
    changed = 0
    for candidate in store.list("candidate"):
        value = background(candidate, in_tube)
        if candidate.get("background") != value:
            if value is None:
                candidate.pop("background", None)
            else:
                candidate["background"] = value
            store.put("candidate", candidate)
            changed += 1
    return changed


def _sample(store, sample_id, screen=None):
    """The sample's spectra with their picked peaks, its NMR solvent, its known compounds in anchor order and the
    ``solvent_states`` of its reaction solvents. A reaction solvent the data show absent is no known at all (it explains
    no line); one not verified is a known that sets no offset (``reference``).
    ``screen``: a comparison not saved yet (its spectra are the sample's); else the last one saved."""
    from .processing import normalize_solvent
    if screen is None:
        screen = store.last("spectral-screen") or {}
    scans = {scan.get("experiment_id"): scan for scan in screen.get("scans", [])}
    experiments = [item for item in store.list("experiment") if item["id"] in scans and (sample_id is None or item.get("sample_id") == sample_id)]
    solvent = normalize_solvent(next((item.get("solvent") for item in experiments if item.get("solvent")), ""))
    listed = {}
    for candidate in store.list("candidate"):
        if candidate.get("included", True) and candidate.get("smiles"):
            listed.setdefault(_canonical(candidate["smiles"]), candidate["id"])
    known = tube_knowns(store)
    standards, solvents = known["standards"], known["solvents"]
    states = solvent_states(experiments, scans, solvent, solvents)
    absent = {key for key, state in states.items() if state["state"] == "absent"}
    knowns = []   # (role, canonical SMILES, owner, lines)
    for role, keys in (("internal standard", standards), ("reaction solvent", solvents)):
        for key in keys:
            lines = measured_lines(key, solvent) if key and key not in absent else None
            if lines and all(item[1] != key for item in knowns):
                verified = role != "reaction solvent" or states[key]["state"] == "verified"
                knowns.append((role if verified else UNVERIFIED, key, listed.get(key) or lines["name"], lines))
    for key, owner in listed.items():   # any other listed compound with measured shifts: a residue, a reagent
        # an acid or base moves with protonation: pyridine as pyridinium (0.3 to 0.9 ppm downfield) moved a nitrosation tube's
        # whole 1H scale by -0.10 ppm, so it is compared through its measured shifts but never anchors the reference
        if _ionizable(key) or key in solvents:
            continue
        lines = measured_lines(key, solvent) if all(item[1] != key for item in knowns) else None
        if lines:
            knowns.append(("listed", key, owner, lines))
    residual = _residual(solvent)
    if residual:
        knowns.append(("nmr solvent", None, NMR_SOLVENT, residual))
    return experiments, scans, solvent, knowns


IONIZABLE = ("[NX3;H2,H1,H0;!$(N-[C,S,P]=[O,S,N]);!$(N-a);!$(N-[N,O])]", "[nX2;r6]", "[nX2;r5]",
             "[CX3](=O)[OX2H1]", "[SX4](=O)(=O)[OX2H1]", "[PX4](=O)[OX2H1]")   # basic amine, pyridine-type and imidazole-type N; acids


def _ionizable(smiles) -> bool:
    """Whether a compound can be protonated or deprotonated in a crude (an amine, a pyridine or imidazole, a
    carboxylic, sulfonic or phosphonic acid): its shifts then move with the acidity of the tube."""
    from rdkit import Chem

    molecule = Chem.MolFromSmiles(smiles or "")
    return molecule is not None and any(molecule.HasSubstructMatch(Chem.MolFromSmarts(pattern)) for pattern in IONIZABLE)


def _residual(solvent):
    """The residual NMR solvent's lines as a known: the residual 1H line, the C-D multiplet and the residual C-H."""
    from .processing import RESIDUAL_1H, RESIDUAL_13C, SOLVENT_13C_MULTIPLET
    if solvent not in RESIDUAL_1H and solvent not in SOLVENT_13C_MULTIPLET:
        return None
    carbons = [(SOLVENT_13C_MULTIPLET[solvent][0], "C-D multiplet", True)] if solvent in SOLVENT_13C_MULTIPLET else []
    return {"name": f"residual {solvent}", "1H": [(RESIDUAL_1H[solvent], "residual", True)] if solvent in RESIDUAL_1H else [],
            "13C": carbons, "pairs": [(RESIDUAL_1H[solvent], RESIDUAL_13C[solvent])] if solvent in RESIDUAL_1H and solvent in RESIDUAL_13C else [],
            "multiplet": SOLVENT_13C_MULTIPLET.get(solvent)}


def _peaks(scan):
    """A scan's picked peaks as (id, position list, height): 1D peaks by prominence, 2D cross-peaks by magnitude."""
    found = []
    for peak in scan.get("peaks", []):
        if "positions" in peak:
            found.append((peak["id"], list(peak["positions"]), abs(peak.get("magnitude") or peak.get("intensity") or 0.)))
        else:
            found.append((peak["id"], [peak["ppm"]], abs(peak.get("prominence") or peak.get("intensity") or 0.)))
    return found


def _kind(experiment):
    isotopes = list(experiment.get("isotopes") or [])
    if experiment.get("dimension") == 2:
        return "HSQC" if sorted(isotopes) == ["13C", "1H"] and experiment.get("kind") in ("HSQC", "HMQC") else experiment.get("kind")
    return isotopes[0] if isotopes else None


def _hydrogen_counts(smiles, environments):
    """Hydrogens of a symmetric standard per line, from its structure: "ArH" the aromatic C-H hydrogens, a label naming
    CH3 (CH3, OCH3, C(CH3)3) the methyl hydrogens, "CH2" the CH2 hydrogens; None when a label is none of these."""
    from rdkit import Chem
    molecule = Chem.MolFromSmiles(smiles or "")
    if molecule is None:
        return None
    atoms = [atom for atom in molecule.GetAtoms() if atom.GetAtomicNum() == 6]
    counts = {"ArH": sum(atom.GetTotalNumHs() for atom in atoms if atom.GetIsAromatic()),
              "CH3": sum(3 for atom in atoms if atom.GetTotalNumHs() == 3),
              "CH2": sum(2 for atom in atoms if atom.GetTotalNumHs() == 2 and not atom.GetIsAromatic())}
    found = [counts["ArH"] if label == "ArH" else counts["CH3"] if "CH3" in label else counts["CH2"] if label == "CH2" else None
             for label in environments]
    return None if any(not count for count in found) else found


def _anchor_offset(lines, peaks, isotopes, fewest=FEWEST_ANCHOR_LINES, hydrogens=None, admit=None, search=SEARCH_PPM):
    """The offsets (measured - picked), one per axis, that a known's anchor lines give, or None.

    ``lines`` are positions with one value per axis (a 1D line, or an HSQC C-H pair matched on both axes at once).
    Each line may take one of the ``CHOICES`` tallest picked peaks within ``SEARCH_PPM`` on every axis, or none: the
    choice kept uses the most lines, at least ``fewest``, whose offsets agree within ``AGREE_PPM`` on every axis, the
    tallest of those (then the smallest spread): a known's anchor lines are its own tall ones, and two small lines of
    other compounds that happened to agree more closely moved a screen vial's scale +0.14 ppm off its internal
    standard. ``hydrogens`` (one count per line, for an internal standard's singlets): the chosen peaks' heights must
    stand in the ratio of the counts within ``HEIGHT_RATIO``. So a crowded window, or one line moved by hydrogen
    bonding (a carbonyl), does not spoil the anchor. ``admit`` (one set of peak ids per line): the peaks each line may
    take (an edited HSQC's cross-peaks of the sign its carbon gives); ``search``: how far each axis is searched."""
    from itertools import product
    options = []
    for index, line in enumerate(lines):
        near = sorted((peak for peak in peaks if (admit is None or peak[0] in admit[index]) and all(
            abs(peak[1][axis] - line[axis]) <= search[isotope] for axis, isotope in enumerate(isotopes))), key=lambda peak: -peak[2])
        options.append([None] + [([line[axis] - peak[1][axis] for axis in range(len(isotopes))], peak[2]) for peak in near[:CHOICES]])
    best = None
    for chosen in product(*options):
        used = [offset for offset, _ in (item for item in chosen if item is not None)]
        height = sum(size for _, size in (item for item in chosen if item is not None))
        if hydrogens:   # per hydrogen, every chosen line within HEIGHT_RATIO of every other
            per = [size / count for item, count in zip(chosen, hydrogens) if item is not None and count for _, size in [item]]
            if len(per) >= 2 and max(per) > HEIGHT_RATIO * min(per):
                continue
        if len(used) < fewest:
            continue
        spreads = [max(item[axis] for item in used) - min(item[axis] for item in used) for axis in range(len(isotopes))]
        if any(spread > AGREE_PPM[isotope] for spread, isotope in zip(spreads, isotopes)):
            continue
        score = (len(used), height, -sum(spread / AGREE_PPM[isotope] for spread, isotope in zip(spreads, isotopes)))
        if best is None or score > best[0]:
            best = (score, [sorted(item[axis] for item in used)[len(used) // 2] for axis in range(len(isotopes))])
    return best[1] if best else None


def _carbon_hydrogens(label):
    """The hydrogens on the one carbon a table label names ("CH2(2,5)" 2, "OCH3" 3, "CHO" 1), or None when it names
    none or more than one ("CH2CH3", "ArH")."""
    found = re.findall(r"CH(\d?)", label or "")
    return int(found[0] or 1) if len(found) == 1 else None


def _hsqc_peaks(scan):
    """An HSQC scan's cross-peaks as (id, [1H, 13C], height, class): class +1 for CH or CH3 and -1 for CH2 by the
    edited map's sign (``fragments._edited_sign``), None when the map's signs say nothing."""
    from .fragments import _edited_sign
    sign = _edited_sign(scan.get("peaks") or []) if scan.get("signs_usable", True) else None
    return [(peak["id"], list(peak["positions"]), abs(peak.get("magnitude") or peak.get("intensity") or 0.),
             None if sign is None else 1 if (peak.get("intensity") or 0.) * sign > 0 else -1) for peak in scan.get("peaks") or []]


def _solvent_state(lines, hsqc=None, carbon=None, offset=None, smiles="") -> dict:
    """Whether the tube's own data show a reaction solvent of the scheme: ``{"state", "by", "sentence", "missing"}``.

    The scheme names the solvent the reaction was run in, not what the NMR tube holds: an evaporated crude can hold none.
    Taken as known to be there, tetrahydrofuran anchored a crude's 13C scale on two lines of other compounds (moving it
    0.34 ppm) and was called found on the left-over alcohol's CH-OH cross-peak (3.77 / 67.0, positive: a CH), while the
    edited HSQC had no CH2 cross-peak at its O-CH2 and the 13C no line at 67.9. So it is verified from the strongest data
    the sample has, and only then anchors a scale and is the medium:

    - an HSQC (``hsqc``: ``_hsqc_peaks``): each C-H pair of its table has a cross-peak within ``SOLVENT_SEARCH_PPM``, of the
      sign its carbon gives where the map is edited and the table names that carbon, all at one offset within
      ``AGREE_PPM``. "absent" otherwise.
    - else a 13C spectrum (``carbon``: ``_peaks`` of it): its carbons that bear hydrogen (a carbonyl moves with
      hydrogen bonding) each have a line at one offset: within ``AGREE_PPM`` of the deuterated solvent's own line
      (``offset``, the C-D multiplet's), or, without one, shared by at least two lines. "absent" otherwise; one line
      with no C-D multiplet to agree with says nothing ("unverified").
    - else a 1H spectrum alone: "unverified". A line at its place can be any compound's: a clean sample of the
      scheme's alcohol had its CH-OH (3.80) and CH2 (1.7-1.8) fitted as THF's two lines in the ratio of their hydrogens,
      and its scale was moved 0.09 ppm on them.
    ``missing``: the signals with no peak at the common offset, as ``distinct["missing"]`` items (for the floor)."""
    from . import connectivity

    name = lines["name"]
    if hsqc:
        pairs = [list(pair) for pair in lines["pairs"]]
        if pairs:
            kinds = {ppm: _carbon_hydrogens(environment) for ppm, environment, _ in lines["13C"]}
            # a carbon with a large one-bond coupling (CH2Cl2) has no sign to judge by (``connectivity._sign_judged``)
            unjudged = connectivity.sign_classes(smiles)[1]
            wanted = [None if unjudged or kinds.get(c) is None else 1 if kinds[c] in (1, 3) else -1 for _, c in pairs]
            admit = [{peak[0] for peak in hsqc if sign is None or peak[3] is None or peak[3] == sign} for sign in wanted]
            where = ", ".join(f"{h:.2f} / {c:.1f}" for h, c in pairs)
            if _anchor_offset(pairs, hsqc, ["1H", "13C"], len(pairs), admit=admit, search=SOLVENT_SEARCH_PPM) is not None:
                return {"state": "verified", "by": "HSQC", "missing": [], "sentence": (
                    f"The HSQC shows {name} at its C-H pairs ({where} ppm in this solvent), each of its kind, at one offset.")}
            signed = any(sign is not None for sign in wanted) and any(peak[3] is not None for peak in hsqc)
            return {"state": "absent", "by": "HSQC", "missing": [{"kind": "HSQC", "position": pair} for pair in pairs], "sentence": (
                f"The scheme names {name} as the reaction solvent, but the HSQC shows no {'cross-peak of the right sign' if signed else 'cross-peak'} "
                f"at its C-H pairs ({where} ppm in this solvent) at one offset: the tube's data do not show it, so the scales are not "
                "referenced on it and its places are left to the other compounds.")}
    if carbon:
        protonated = sorted({c for _, c in lines["pairs"]}) or [ppm for ppm, _, anchor in lines["13C"] if anchor]
        where = ", ".join(f"{c:.1f}" for c in protonated)
        if protonated and (offset is not None or len(protonated) >= FEWEST_ANCHOR_LINES):
            if offset is not None:
                seen = [any(abs(peak[1][0] + offset - c) <= AGREE_PPM["13C"] for peak in carbon) for c in protonated]
                ok = all(seen)
            else:
                ok = _anchor_offset([[c] for c in protonated], carbon, ["13C"], len(protonated)) is not None
                seen = [ok] * len(protonated)
            if ok:
                return {"state": "verified", "by": "13C", "missing": [], "sentence": (
                    f"The 13C spectrum shows {name}'s carbons ({where} ppm in this solvent) at one offset"
                    + (" with the deuterated solvent's line." if offset is not None else "."))}
            return {"state": "absent", "by": "13C", "missing": [{"kind": "13C", "position": [c]} for c, hit in zip(protonated, seen) if not hit],
                    "sentence": (f"The scheme names {name} as the reaction solvent, but the 13C spectrum has no line at its carbons ({where} ppm "
                                 "in this solvent) at " + ("the offset the deuterated solvent's line gives" if offset is not None else "one offset")
                                 + ": the tube's data do not show it, so the scales are not referenced on it.")}
    return {"state": "unverified", "by": "1H", "missing": [], "sentence": (
        f"The scheme names {name} as the reaction solvent; no HSQC or 13C spectrum tests its carbons, and a 1H line at its place "
        "can be any compound's, so it is not verified and no scale is referenced on it.")}


def solvent_states(experiments, scans, solvent, keys) -> dict:
    """``_solvent_state`` of each reaction solvent (canonical SMILES in ``keys``) with measured lines in ``solvent``, read
    from the sample's scans (``{experiment id: scan}``): its first HSQC with peaks, its first 1D 13C with peaks (and the
    offset its C-D multiplet gives)."""
    hsqc, carbon, offset = None, None, None
    residual = _residual(solvent)
    for experiment in experiments:
        scan, kind = scans.get(experiment["id"]) or {}, _kind(experiment)
        if kind == "HSQC" and hsqc is None and scan.get("peaks"):
            hsqc = _hsqc_peaks(scan)
        elif kind == "13C" and carbon is None and scan.get("peaks"):
            carbon = _peaks(scan)
            if residual and residual.get("multiplet") and _mhz(experiment):
                wanted = [[ppm] for ppm in _multiplet_lines(residual["multiplet"], _mhz(experiment))]
                found = _anchor_offset(wanted, carbon, ["13C"], len(wanted))
                offset = found[0] if found else None
    states = {}
    for key in keys:
        lines = measured_lines(key, solvent) if key else None
        if lines:
            states[key] = _solvent_state(lines, hsqc, carbon, offset, key)
    return states


def _raw_scans(store, sample_id) -> tuple:
    """(experiments, ``{id: scan}``) of a sample's HSQC and 1D 13C spectra picked from their arrays, before any
    comparison: the HSQC by ``scan_hc``, the 13C as its local maxima from five times the noise. Kept per
    arrays (``_RAW``): conditioning asks once per 1D spectrum."""
    from scipy.signal import find_peaks

    from .multispectral import hc_kind, scan_hc
    from .processed_spectra import effective_experiment
    from .spectral_screen import DEFAULT_TOLERANCES, noise_sd

    experiments, scans = [], {}
    for original in store.list("experiment"):
        if sample_id is not None and original.get("sample_id") != sample_id or original.get("role") == "reference":
            continue
        if not original.get("data_hash"):
            continue
        experiment = effective_experiment(store, original)
        kind = _kind(experiment)
        if kind not in ("HSQC", "13C") or kind == "HSQC" and hc_kind(experiment) not in ("HSQC", "HMQC"):
            continue
        key = (experiment.get("data_hash"), tuple(axis.get("values_hash") for axis in experiment.get("axes") or []))
        if key not in _RAW:
            axes = [store.read_array(axis["values_hash"]) for axis in experiment["axes"]]
            data = np.asarray(store.read_array(experiment["data_hash"]), dtype=float)
            if kind == "HSQC":
                _RAW[key] = scan_hc(experiment, axes, data, DEFAULT_TOLERANCES)
            else:
                tops, found = find_peaks(data, height=5. * noise_sd(data))
                _RAW[key] = {"peaks": [{"id": f"raw-{index}", "ppm": float(axes[0][index]), "prominence": float(height)}
                                       for index, height in zip(tops, found["peak_heights"])]}
        experiments.append(experiment)
        scans[experiment["id"]] = _RAW[key]
    return experiments, scans


_RAW = {}


def _sourced(lines, isotope, ppm):
    """Whether a known's shift may set an offset: the line comes from a source (``STANDARDS`` marks the others)."""
    line = next((line for line in lines[isotope] if abs(line[0] - ppm) < 1e-6), None)
    return line is None or line[2]


def _silyl_listed(store) -> bool:
    """Whether a listed compound other than TMS itself and silicone grease (its line stands at 0.07, outside
    ``processing.TMS_PPM``) has a methyl on silicon, whose singlet can stand at 0.00."""
    from rdkit import Chem
    methyl_on_si = Chem.MolFromSmarts("[CH3][Si]")
    exempt = {_canonical("C[Si](C)(C)C")} | {_canonical(smiles) for _, _, smiles in GREASE}
    for candidate in store.list("candidate"):
        mol = Chem.MolFromSmiles(candidate.get("smiles") or "") if "Si" in (candidate.get("smiles") or "") else None
        if mol is not None and mol.HasSubstructMatch(methyl_on_si) and _canonical(candidate["smiles"]) not in exempt:
            return True
    return False


def reference(store, sample_id, screen=None) -> dict:
    """Each spectrum's shift offset from compounds known to be in the sample: ``{experiment_id: {"offset_ppm": {isotope:
    ppm}, "anchor": str, "anchors": {isotope: name}, "note": str, "kind"}}``. The offset is added to a picked position to put it
    on the known compounds' measured scale.

    A 1H spectrum processing referenced on TMS (``processing.TMS_PPM``) keeps that scale: offset 0, anchor "TMS". Else
    in each spectrum the first known whose anchor lines are all seen, and agree, sets the offset of that nucleus:
    the internal standard, then the reaction solvent where the tube's data verify it (``_solvent_state``; one not
    verified sets none), then any other listed compound with measured shifts, then the
    residual NMR solvent. A standard with a single line anchors on it alone, and so does an inert reaction solvent
    (``INERT_ANCHORS``). A spectrum where none is seen takes the sample's offset of that nucleus from its 1D spectrum
    (a COSY, whose knowns are singlets, always does). 0 with the anchor "none" when nothing is known.
    ``screen``: a comparison not saved yet, whose spectra are read (``sample_id`` None: all of them).
    """
    experiments, scans, _, knowns = _sample(store, sample_id, screen)
    silyl = _silyl_listed(store)
    found = {}
    for experiment in experiments:
        kind, peaks = _kind(experiment), _peaks(scans[experiment["id"]])
        offsets, anchors = {}, {}
        isotopes = ["1H", "13C"] if kind == "HSQC" else [kind] if kind in ("1H", "13C") else []
        # The residual NMR solvent of a 1H spectrum: processing referenced the spectrum on it (its processing record is
        # aligned or reviewed), so its offset is 0 by construction; else the line conditioning fitted for it (the scan's "medium").
        # Sought among the picked peaks instead, where an exclusion window has set its own peak aside, the tallest other
        # line within reach was taken for it (a thiol singlet 0.061 ppm away, a product line 0.109 ppm away)
        fitted = {line["owner"]: line["ppm"] for line in scans[experiment["id"]].get("medium", []) if kind == "1H"}
        last = (store.list("spectrum-processing", experiment_id=experiment["id"])[-1:] or [{}])[0] if kind == "1H" else {}
        referenced = last.get("alignment_status") in ("aligned", "reviewed") and last.get("alignment_ppm") is not None
        if ((last.get("provenance") or {}).get("alignment") or {}).get("anchor") == "TMS":
            if silyl:   # processing cannot see the list: a listed silyl methyl (a TBS group) may be the line it took
                referenced = False   # not on the residual line either: the knowns below measure every offset
            else:
                offsets["1H"], anchors["1H"] = 0., "TMS"   # referenced on TMS (``processing.TMS_PPM``): it outranks every known
        for axis, isotope in enumerate(isotopes):   # an HSQC's C-H pairs match on both axes; each axis takes its own anchor
            if isotope in offsets:
                continue
            for role, key, _, lines in knowns:
                if role == UNVERIFIED:
                    continue
                if role == "nmr solvent" and kind == "1H" and lines.get("1H") and (referenced or lines.get("name") in fitted):
                    offsets[isotope] = 0. if referenced else lines["1H"][0][0] - fitted[lines["name"]]
                    anchors[isotope] = lines["name"]
                    break
                fewest, hydrogens = FEWEST_ANCHOR_LINES, None
                if kind == "HSQC":   # pairs whose shift on this axis comes from a source
                    wanted = [list(pair) for pair in lines["pairs"] if _sourced(lines, isotope, pair[axis])]
                elif kind == "13C" and lines.get("multiplet") and _mhz(experiment):   # the C-D multiplet: all its lines at once
                    wanted = [[ppm] for ppm in _multiplet_lines(lines["multiplet"], _mhz(experiment))]
                    fewest = len(wanted)
                else:
                    wanted = [[ppm] for ppm, _, anchor in lines[kind] if anchor]
                    if role == "internal standard" and kind == "1H":   # its singlets in the ratio of their hydrogens
                        hydrogens = _hydrogen_counts(key, [environment for _, environment, anchor in lines[kind] if anchor])
                if role == "nmr solvent" and kind != "13C":   # one line by nature, and the last resort: it moves with what is dissolved
                    fewest = 1
                elif len(wanted) == 1 and (role == "internal standard" or role == "reaction solvent" and lines["name"] in INERT_ANCHORS):
                    fewest = 1   # in the tube, with one line only, and a line that does not move with the medium: that line
                offset = _anchor_offset(wanted, peaks, isotopes, fewest, hydrogens) if wanted else None
                if offset is not None:
                    offsets[isotope], anchors[isotope] = offset[axis], lines["name"]
                    break
        found[experiment["id"]] = {"kind": kind, "offset_ppm": offsets, "anchors": anchors}
    sample = {}   # the 1D spectra's offsets: what a spectrum that shows no known takes
    for record in found.values():
        if record["kind"] in ("1H", "13C") and record["kind"] in record["offset_ppm"]:
            sample.setdefault(record["kind"], (record["offset_ppm"][record["kind"]], record["anchors"][record["kind"]]))
    result = {}
    for experiment_id, record in found.items():
        isotopes = {"HSQC": ["1H", "13C"], "COSY": ["1H"], "1H": ["1H"], "13C": ["13C"]}.get(record["kind"], [])
        seen = [isotope for isotope in isotopes if isotope in record["offset_ppm"]]   # anchored in this spectrum itself
        notes = []
        for isotope in isotopes:
            if isotope not in record["offset_ppm"]:
                offset, name = sample.get(isotope, (0., "none"))
                record["offset_ppm"][isotope], record["anchors"][isotope] = offset, name
                notes.append(f"{isotope} from the sample's 1D spectrum" if name != "none" else f"no known compound seen for {isotope}")
        result[experiment_id] = {"kind": record["kind"], "offset_ppm": record["offset_ppm"], "anchors": record["anchors"], "seen": seen,
                                 "anchor": ", ".join(dict.fromkeys(record["anchors"].values())) or "none", "note": "; ".join(notes)}
    return result


SHIFT_FLOOR = {"1H": 0.01, "13C": 0.1}   # an offset smaller than this moves no scale


def shifts(store, screen) -> dict:
    """The scale moves the knowns ask for in a comparison not saved yet: ``{experiment id: {"ppm": [per axis],
    "nuclei": [per axis], "anchor": name}}``, for spectra where a compound known to be there (not the residual NMR
    solvent, which moves with what is dissolved) set the offset in that spectrum itself, by at least ``SHIFT_FLOOR``. A
    move beyond ``MOST_AFTER_SOLVENT`` on a spectrum referenced on its residual solvent line is refused: the entry
    then has ``"refused"`` (the sentence) and moves nothing."""
    from .processed_spectra import current_processing, tube_offsets

    moves = {}
    for experiment_id, record in reference(store, None, screen).items():
        nuclei = [isotope for isotope in record["seen"] if not record["anchors"][isotope].startswith("residual ")]
        if record.get("kind") not in (None, "1H", "13C") and "1H" in tube_offsets(store, store.get("experiment", experiment_id)):
            nuclei = [isotope for isotope in nuclei if isotope != "1H"]   # a map's 1H axis follows the tube's 1D 1H spectrum
        processing = current_processing(store, experiment_id) or {}
        on_solvent = processing.get("alignment_status") in ("aligned", "reviewed") and processing.get("provenance", {}).get("alignment", {}).get("observed_ppm") is not None
        if on_solvent and set(record["offset_ppm"]) == {"13C"}:   # a 1D 13C on the deuterated solvent's own C-D multiplet, which a dissolved compound does not
            nuclei = []                              # outrank (a DBU-rich crude: CH2Cl2 moved the 13C scale 0.35 ppm, the standard read 0.3 low)
        far = [isotope for isotope in nuclei if on_solvent and abs(record["offset_ppm"][isotope]) > MOST_AFTER_SOLVENT[isotope]]
        if far:   # referenced on its residual solvent line already: a move this large is a wrong match, not a missed offset
            isotope = far[0]
            moves[experiment_id] = {"ppm": [0.] * len(nuclei), "nuclei": nuclei, "anchor": record["anchors"][isotope], "refused": (
                f"{record['anchors'][isotope]} would move the {isotope} scale by {record['offset_ppm'][isotope]:+.2f} ppm, more than the "
                f"{MOST_AFTER_SOLVENT[isotope]:g} ppm the residual solvent referencing could have missed: the lines it matched are "
                "probably not its own, so the scale was left as it is.")}
            continue
        if any(abs(record["offset_ppm"][isotope]) >= SHIFT_FLOOR[isotope] for isotope in nuclei):
            ordered = [isotope for isotope in ("1H", "13C") if isotope in record["offset_ppm"]]   # the axes' order: 1H, then 13C
            moves[experiment_id] = {"ppm": [record["offset_ppm"][isotope] if isotope in nuclei else 0. for isotope in ordered],
                                    "nuclei": ordered, "anchor": ", ".join(dict.fromkeys(record["anchors"][isotope] for isotope in nuclei))}
    return moves


def with_measured(sources, candidates, solvent, known) -> dict:
    """``sources`` ({compound id: prediction}) with the measured shifts of the tube's knowns in place of predicted ones:
    ``known`` holds their canonical SMILES (``tube_knowns``: the internal standard and the reaction solvent). Each
    predicted resonance of such a compound takes its nearest measured line of that nucleus, with the width
    ``MATCH_PPM`` (measured in trace amounts; a solvent-rich tube moves them a little). Any other listed compound keeps
    its prediction, also one the tables hold; one already given measured shifts (the chemist's library) keeps them."""
    from copy import deepcopy

    from .measured_library import SOURCE_KIND, _measured
    result = dict(sources)
    for candidate in candidates:
        source = sources.get(candidate["id"])
        lines = (measured_lines(candidate.get("smiles") or "", solvent) if source and source.get("source_kind") != SOURCE_KIND
                 and _canonical(candidate.get("smiles")) in known else None)
        if not lines:
            continue
        measured, changed = deepcopy(source), 0
        for nucleus, rows in measured.get("bundle", {}).get("resonances", {}).items():
            values = [line[0] for line in lines.get(nucleus, [])]
            for row in rows if values else ():
                if isinstance(row.get("shift_ppm"), (int, float)):
                    _measured(row, min(values, key=lambda value: abs(value - row["shift_ppm"])), MATCH_PPM[nucleus])
                    changed += 1
        if changed:
            measured.update(id=f"{source['id']}:measured-{lines['name']}", source_kind=KNOWN_KIND, known={"name": lines["name"], "resonances": changed})
            result[candidate["id"]] = measured
    return result


KNOWN_KIND = "measured-known"   # ``source_kind`` of a prediction whose shifts were replaced by a known's measured ones


def _side_lines(peaks, isotope, frequency_mhz):
    """1D picked peaks that are 13C satellites or wings of a much taller peak: ``{peak id: (what, parent id)}``.

    A satellite counts only with its partner: the two stand at ±J/2 about the parent (within ``SATELLITE_PAIR_HZ``),
    so a real doublet that happens to lie at one satellite's place (a para-substituted ring beside a large singlet)
    is not taken for one."""
    found = {}
    for parent_id, (parent_ppm,), parent_height in peaks:
        if isotope == "1H" and frequency_mhz:
            sides = {-1: [], 1: []}
            for peak_id, (ppm,), height in peaks:
                gap_hz = abs(ppm - parent_ppm) * frequency_mhz
                if peak_id != parent_id and SATELLITE_HZ[0] <= gap_hz <= SATELLITE_HZ[1] and SATELLITE_SHARE[0] <= height / parent_height <= SATELLITE_SHARE[1]:
                    sides[1 if ppm > parent_ppm else -1].append((gap_hz, peak_id))
            for low_hz, low in sides[-1]:
                for high_hz, high in sides[1]:
                    if abs(low_hz - high_hz) <= SATELLITE_PAIR_HZ:
                        found.setdefault(low, ("satellite", parent_id))
                        found.setdefault(high, ("satellite", parent_id))
        wing = WING_HZ / frequency_mhz if isotope == "1H" and frequency_mhz else WING_PPM.get(isotope, 0.)
        for peak_id, (ppm,), height in peaks:
            if peak_id != parent_id and abs(ppm - parent_ppm) <= wing and height <= WING_SHARE * parent_height:
                found.setdefault(peak_id, ("wing", parent_id))
    return found


def explained(store, sample_id, screen=None) -> list[dict]:
    """Every picked signal of the sample that a known accounts for: ``{"experiment_id", "peak_id", "position" (as
    picked), "corrected" (after ``reference``), "owner", "why"}``. ``owner`` is a listed compound's id, "nmr solvent",
    "water", or "satellite of <owner>" / "wing of <owner>" (the owner of the taller peak, or "the peak at <ppm>").
    A picked signal not in this list is open. ``screen``: the scans to read (the data-first stage's, before any
    comparison of this analysis is saved); else the last comparison saved."""
    if screen is None:
        screen = store.last("spectral-screen") or {}   # read once (megabytes); its rows give the cross-peaks the listed compounds predict
    experiments, scans, solvent, knowns = _sample(store, sample_id, screen)
    offsets = reference(store, sample_id, screen)
    water = measured_lines("O", solvent)
    found = []
    partners = _partners(experiments, scans)
    roles = {name: role for role, _, name, _ in knowns}
    for experiment in experiments:
        kind, peaks = _kind(experiment), _peaks(scans[experiment["id"]])
        shift = offsets[experiment["id"]]["offset_ppm"]
        owned = {}
        wet = []   # (height, peak id, position, ppm): the lines water could be; it is one line, the tallest of them
        for peak_id, position, size in peaks:
            if kind in ("1H", "13C"):
                ppm = position[0] + shift.get(kind, 0.)
                owner = None
                for _, _, name, lines in knowns:
                    multiplet = lines.get("multiplet") if kind == "13C" and _mhz(experiment) else None
                    if multiplet and any(abs(ppm - line) <= MATCH_PPM["13C"] / 2 for line in _multiplet_lines(multiplet, _mhz(experiment))):
                        owner = (name, f"a line of the {lines['name']} multiplet")
                        break
                    line = next((line for line in lines[kind] if abs(ppm - line[0]) <= MATCH_PPM[kind]), None)
                    if line:
                        owner = (name, f"{lines['name']} {line[1]}, measured at {line[0]:.2f} ppm")
                        break
                if owner is None and kind == "1H" and water and any(abs(ppm - line[0]) <= WATER_PPM for line in water["1H"]):
                    wet.append((size, peak_id, position, ppm))
                    continue
                if owner:
                    owned[peak_id] = owner
                    found.append({"experiment_id": experiment["id"], "peak_id": peak_id, "position": position,
                                  "corrected": [ppm], "owner": owner[0], "why": owner[1]})
            elif kind == "HSQC":
                corrected = [position[0] + shift.get("1H", 0.), position[1] + shift.get("13C", 0.)]
                for _, _, name, lines in knowns:
                    pair = next((pair for pair in lines["pairs"] if abs(corrected[0] - pair[0]) <= 2 * MATCH_PPM["1H"]
                                 and abs(corrected[1] - pair[1]) <= 2 * MATCH_PPM["13C"]), None)
                    if pair:
                        owned[peak_id] = (name, "")
                        found.append({"experiment_id": experiment["id"], "peak_id": peak_id, "position": position, "corrected": corrected,
                                      "owner": name, "why": f"{lines['name']} C-H, measured at {pair[0]:.2f} / {pair[1]:.1f} ppm"})
                        break
        if wet:   # every line of a crude's 1.4-1.7 ppm envelope was water's before (a ring's CH2 multiplets read as 93 H of water)
            _, peak_id, position, ppm = max(wet, key=lambda item: item[0])
            owned[peak_id] = (WATER, f"water, measured at {water['1H'][0][0]:.2f} ppm in this solvent: the tallest line within {WATER_PPM} ppm")
            found.append({"experiment_id": experiment["id"], "peak_id": peak_id, "position": position, "corrected": [ppm],
                          "owner": WATER, "why": owned[peak_id][1]})
        if kind in ("1H", "13C"):
            heights = {peak_id: position[0] for peak_id, position, _ in peaks}
            for peak_id, (what, parent) in _side_lines(peaks, kind, _mhz(experiment)).items():
                # A wing only beside a known's line (the solvent, the standard): in an ordinary crude a minor
                # compound's line 30 Hz from a major one's is not one (a published Wittig crude has such lines).
                # And never a line with a COSY or HSQC cross-peak of its own: that is a compound's signal.
                if peak_id in owned or what == "wing" and (parent not in owned or kind == "1H" and any(
                        abs(heights[peak_id] - partner) <= PARTNER_PPM for partner in partners)):
                    continue
                whose = owned[parent][0] if parent in owned else f"the peak at {heights[parent]:.2f} ppm"
                found.append({"experiment_id": experiment["id"], "peak_id": peak_id, "position": [heights[peak_id]],
                              "corrected": [heights[peak_id] + shift.get(kind, 0.)], "owner": f"{what} of {whose}",
                              "side": what, "parent": [heights[parent], heights[parent] + shift.get(kind, 0.)],
                              "why": (f"a ¹³C satellite of {whose}" if what == "satellite" else f"a wing of {whose}, under 1 % of its height")})
        elif kind in ("HSQC", "COSY"):   # flanks, copies, aliases and ridges of the strongest cross-peaks (map_artifacts)
            from .map_artifacts import map_artifacts_of
            axes = ("1H", "13C") if kind == "HSQC" else ("1H", "1H")
            for flag in map_artifacts_of(store, experiment["id"], screen):
                if flag["peak_id"] in owned:
                    continue
                parent = owned.get(flag.get("owner_peak_id"))
                whose = parent[0] if parent else "the cross-peak at " + " / ".join(f"{value:.2f}" for value in flag["owner_position"]) + " ppm"
                found.append({"experiment_id": experiment["id"], "peak_id": flag["peak_id"], "position": list(flag["position"]),
                              "corrected": [value + shift.get(isotope, 0.) for value, isotope in zip(flag["position"], axes)],
                              "owner": f"artifact of {whose}", "why": flag["why"]})
            if kind == "HSQC":
                found += _solvent_lines(experiment["id"], peaks, owned, roles, {item["peak_id"] for item in found}, shift, screen)
    found += _medium_sides(experiments, scans, offsets)
    found += _shifted_water(store, sample_id, experiments, scans, offsets, solvent, water, {item["peak_id"] for item in found})
    # a small molecule confirmed by a cross-peak at its own shift is a compound's line, not a wing, satellite or foot of a taller one
    side = ("wing of ", "satellite of ", "foot of ")
    small = _small_molecules(experiments, scans, solvent, offsets, {item["peak_id"] for item in found if not item["owner"].startswith(side)})
    small += _one_line(store, experiments, scans, offsets, solvent,
                       {item["peak_id"] for item in found + small if not item["owner"].startswith(side)})
    small += _grease(store, experiments, scans, offsets, solvent,
                     {item["peak_id"] for item in found + small if not item["owner"].startswith(side)})
    named = {item["peak_id"] for item in small}
    return [item for item in found if item["peak_id"] not in named] + small


def _shifted_water(store, sample_id, experiments, scans, offsets, solvent, water, taken) -> list[dict]:
    """``explained`` entries for water moved by the medium: when a reaction solvent that accepts hydrogen bonds
    (``WATER_ACCEPTORS``) is large enough in the tube to be taken away as medium, and the sample has an HSQC, the
    tallest 1H line of each spectrum between water's table shift and ``WATER_HIGH_PPM`` that no known explains, with no
    HSQC cross-peak within ``WATER_NEAR_PPM`` (bar the map's artifacts, already in ``taken``), not at a medium line's 13C
    satellite (``WATER_SATELLITE_J``), ``WATER_HZ`` wide at half
    height and ``WATER_SNR`` over the noise. It is then never an open signal nor a compound to propose."""
    import numpy as np
    from rdkit import Chem

    if not water or not any(_kind(experiment) == "HSQC" for experiment in experiments):
        return []
    patterns = [Chem.MolFromSmarts(text) for text in WATER_ACCEPTORS]
    acceptors = {item["name"] for item in medium(store, sample_id, solvent) if item["role"] == "solvent" and item.get("smiles")
                 and any(Chem.MolFromSmiles(item["smiles"]).HasSubstructMatch(pattern) for pattern in patterns)}
    carried = [position[0] + offsets[experiment["id"]]["offset_ppm"].get("1H", 0.) for experiment in experiments if _kind(experiment) == "HSQC"
               for peak_id, position, _ in _peaks(scans[experiment["id"]]) if len(position) == 2 and peak_id not in taken]
    table = water["1H"][0][0]
    found = []
    for experiment in experiments:
        if _kind(experiment) != "1H":
            continue
        peaks = scans[experiment["id"]].get("peaks", [])
        owners = [peak.get("owner") for peak in peaks if peak.get("subtracted")]
        which = next((name for name in owners if name in acceptors), None)
        if which is None:
            continue
        shift = offsets[experiment["id"]]["offset_ppm"].get("1H", 0.)
        mhz = _mhz(experiment) or 400.
        lines = [peak["ppm"] for peak in peaks if peak.get("subtracted") and "ppm" in peak]
        x = y = None
        best = None
        for peak in sorted((peak for peak in peaks if "ppm" in peak and not peak.get("subtracted") and peak["id"] not in taken),
                           key=lambda peak: -(peak.get("prominence") or 0.)):
            ppm = peak["ppm"] + shift
            if not table < ppm <= WATER_HIGH_PPM or (peak.get("prominence_snr") or 0.) < WATER_SNR or peak.get("source_index") is None \
                    or any(abs(ppm - value) <= WATER_NEAR_PPM for value in carried)                     or any(WATER_SATELLITE_J[0] / 2 <= abs(peak["ppm"] - line) * mhz <= WATER_SATELLITE_J[1] / 2 for line in lines):
                continue
            if x is None:
                x = np.asarray(store.read_array(experiment["axes"][0]["values_hash"]), dtype=float)
                y = np.asarray(store.read_array(experiment["data_hash"]), dtype=float)
            width = _width_hz(x, y, int(peak["source_index"]), mhz)
            if WATER_HZ[0] <= width <= WATER_HZ[1]:
                best = (peak, ppm, width)
                break   # the tallest that is all of it
        if best:
            peak, ppm, width = best
            found.append({"experiment_id": experiment["id"], "peak_id": peak["id"], "position": [peak["ppm"]], "corrected": [ppm],
                          "owner": WATER, "why": f"water, shifted by the reaction solvent ({which}): a broad singlet ({width:.0f} Hz) "
                                                 f"with no HSQC cross-peak, measured at {table:.2f} ppm in this solvent alone"})
    return found


def _one_line(store, experiments, scans, offsets, solvent, taken) -> list[dict]:
    """``explained`` entries for the ``ONE_LINE`` compounds in a sample with no HSQC or HMBC and a plain medium: per 1H
    spectrum and compound, the tallest line within ``ONE_LINE_PPM`` of its measured shift in this solvent that no known
    took and the medium did not, a singlet (``SINGLET_HZ``), at most ``ONE_LINE_HZ`` wide at half height, ``ONE_LINE_SNR``
    over the noise, with both 13C satellites at its own J (``ONE_LINE_SATELLITE``). ``basis`` "one line": the
    small-molecule listing takes it although a listed compound predicts a line there; the comparison then decides."""
    import numpy as np

    from . import conditioning

    if any(_kind(experiment) in ("HSQC", "HMBC") for experiment in experiments):
        return []
    ones = [experiment for experiment in experiments if experiment.get("dimension") == 1]
    if not ones or conditioning.mixed_medium(store, ones, {item["id"]: conditioning.inputs(store, item) for item in ones}):
        return []
    near, least, most = ONE_LINE_SATELLITE
    found = []
    for experiment in experiments:
        if _kind(experiment) != "1H":
            continue
        shift = offsets[experiment["id"]]["offset_ppm"].get("1H", 0.)
        mhz = _mhz(experiment) or 400.
        peaks = [peak for peak in scans[experiment["id"]].get("peaks", []) if "ppm" in peak]
        x = y = None
        for smiles, name, coupling in ONE_LINE:
            lines = measured_lines(smiles, solvent)
            if not lines or not lines["1H"]:
                continue
            table = lines["1H"][0][0]
            for peak in sorted(peaks, key=lambda item: -(item.get("prominence") or 0.)):
                height = peak.get("prominence") or 0.
                # within reach of its shift as picked and as referenced: the reference moved whole crudes by 0.11-0.13
                # ppm, taking ethyl acetate's 2.045 singlet to acetone's place and acetone's 2.165 away from it
                if (peak.get("subtracted") or peak["id"] in taken or abs(peak["ppm"] + shift - table) > ONE_LINE_PPM
                        or abs(peak["ppm"] - table) > ONE_LINE_PPM
                        or (peak.get("prominence_snr") or 0.) < ONE_LINE_SNR or peak.get("source_index") is None):
                    continue
                if any(SINGLET_HZ[0] <= abs(other["ppm"] - peak["ppm"]) * mhz <= SINGLET_HZ[1] and (other.get("prominence") or 0.) >= SINGLET_SHARE * height
                       for other in peaks if other is not peak):
                    continue
                # each satellite's place: the satellite seen (its share), covered by a taller line (acetone's lower one
                # stood at 1.5 % in a crude, under another line), or empty; named with none empty and one seen
                there = [[(other.get("prominence") or 0.) / height for other in peaks
                          if abs(other["ppm"] - peak["ppm"] - side * coupling / 2 / mhz) * mhz <= near] for side in (-1, 1)]
                if not all(there) or not any(least <= share <= most for shares in there for share in shares):
                    continue
                if x is None:
                    x = np.asarray(store.read_array(experiment["axes"][0]["values_hash"]), dtype=float)
                    y = np.asarray(store.read_array(experiment["data_hash"]), dtype=float)
                width = _width_hz(x, y, int(peak["source_index"]), mhz)
                if width > ONE_LINE_HZ:
                    continue
                found.append({"experiment_id": experiment["id"], "peak_id": peak["id"], "position": [peak["ppm"]],
                              "corrected": [peak["ppm"] + shift], "owner": name, "basis": "one line",
                              "why": f"a singlet at {name}'s shift in {solvent} ({table:.2f} ppm; {width:.1f} Hz wide, "
                                     f"{peak.get('prominence_snr', 0.):.0f} times the noise, with its 13C satellites "
                                     f"{coupling:.0f} Hz apart); no second signal exists to confirm it"})
                taken = taken | {peak["id"]}
                break   # the tallest that is all of it
    return found


def _grease(store, experiments, scans, offsets, solvent, taken) -> list[dict]:
    """``explained`` entries for grease (``GREASE``): the residue table's regions for this solvent, with the rule's
    conditions (``GREASE_HZ``, ``GREASE_RATIO``, ``GREASE_CARBONS``); the owner is the table's name."""
    import numpy as np

    from .common_impurities import library

    table = {item["name"]: item for item in library()["compounds"]}
    regions = {}
    for name, _, _ in GREASE:
        for signal in (table.get(name) or {}).get("signals", []):
            region = (signal.get("regions_ppm") or {}).get(solvent)
            if region:
                regions[(name, signal["environment"])] = region
    carried = [[position[0] + offsets[experiment["id"]]["offset_ppm"].get("1H", 0.), position[1] + offsets[experiment["id"]]["offset_ppm"].get("13C", 0.)]
               for experiment in experiments if _kind(experiment) == "HSQC" for _, position, _ in _peaks(scans[experiment["id"]]) if len(position) == 2]
    hsqc = any(_kind(experiment) == "HSQC" for experiment in experiments)

    def carbon(ppm, near, wanted):   # a cross-peak at this 1H shift with its carbon near the wanted one, or no HSQC
        return not hsqc or any(abs(h - ppm) <= near and abs(c - wanted) <= GREASE_C_PPM for h, c in carried)

    def silicone_carbon(ppm):   # no HSQC, or a cross-peak there with silicone grease's carbon, nearer it than hexamethyldisiloxane's
        def of(name):
            return next((entry["shifts_ppm"].get(solvent) for entry in (table.get(name) or {}).get("carbons", [])), None)
        own, other = of("silicone grease") or GREASE_CARBONS["silicone"], of("hexamethyldisiloxane")
        return not hsqc or any(abs(h - ppm) <= .03 and abs(c - own) <= GREASE_C_PPM and (other is None or abs(c - own) < abs(c - other))
                               for h, c in carried)

    found = []
    for experiment in experiments:
        if _kind(experiment) != "1H":
            continue
        shift = offsets[experiment["id"]]["offset_ppm"].get("1H", 0.)
        mhz = _mhz(experiment) or 400.
        peaks = [peak for peak in scans[experiment["id"]].get("peaks", []) if "ppm" in peak and peak.get("source_index") is not None
                 and not peak.get("subtracted") and peak["id"] not in taken]
        if not peaks:
            continue
        x = np.asarray(store.read_array(experiment["axes"][0]["values_hash"]), dtype=float)
        y = np.asarray(store.read_array(experiment["data_hash"]), dtype=float)

        def near(low, high, wide=.03):
            return [peak for peak in peaks if low - wide <= peak["ppm"] + shift <= high + wide and (peak.get("prominence_snr") or 0.) >= GREASE_SNR]

        def area(low, high):
            inside = (x >= low - shift) & (x <= high - shift)
            return float(abs(np.trapezoid(y[inside], x[inside]))) if inside.sum() > 1 else 0.

        ch2, ch3 = regions.get(("H grease", "CH2")), regions.get(("H grease", "CH3"))
        if ch2 and ch3:
            tallest = max(near(*ch2), key=lambda peak: peak.get("prominence") or 0., default=None)
            methyl = near(*ch3)
            width = _width_hz(x, y, int(tallest["source_index"]), mhz) if tallest else 0.
            if tallest and methyl and GREASE_HZ[0] <= width <= GREASE_HZ[1]:
                at = tallest["ppm"] + shift
                ratio = area(at - .04, at + .04) / (area(ch3[0] - .03, ch3[1] + .03) or 1.)
                if ratio >= GREASE_RATIO and carbon(at, .03, GREASE_CARBONS["CH2"]) and carbon(np.mean(ch3), .05, GREASE_CARBONS["CH3"]):
                    why = (f"grease (a long-chain hydrocarbon): its CH2 envelope at {at:.2f} ppm ({width:.0f} Hz wide) and CH3 at "
                           f"{np.mean(ch3):.2f} in a ratio of {ratio:.0f} : 1 by area" + (", with their HSQC carbons" if hsqc else "")
                           + "; a sharp singlet there would be a small compound's gem-dimethyl, not grease")
                    found += [{"experiment_id": experiment["id"], "peak_id": peak["id"], "position": [peak["ppm"]], "corrected": [peak["ppm"] + shift],
                               "owner": "H grease", "why": why} for peak in [tallest] + methyl]
        silicone = regions.get(("silicone grease", "CH3"))
        if silicone:
            tallest = max(near(*silicone), key=lambda peak: peak.get("prominence") or 0., default=None)
            # Hexamethyldisiloxane, an internal standard, stands at silicone grease's place (0.07 ppm in chloroform; a lab
            # member's standard was named grease, 2026-12-13). A listed compound with a methyl on silicon (the declared
            # standard, a silyl ether) keeps the line for the comparison; with an HSQC the carbon decides.
            if (tallest and _width_hz(x, y, int(tallest["source_index"]), mhz) <= SILICONE_HZ and silicone_carbon(tallest["ppm"] + shift)
                    and not _silyl_listed(store)):
                found.append({"experiment_id": experiment["id"], "peak_id": tallest["id"], "position": [tallest["ppm"]],
                              "corrected": [tallest["ppm"] + shift], "owner": "silicone grease",
                              "why": f"silicone grease: a narrow singlet at {tallest['ppm'] + shift:.2f} ppm, its table place"
                                     + (", with its HSQC carbon nearer silicone grease's than hexamethyldisiloxane's" if hsqc else
                                        "; hexamethyldisiloxane stands at the same place, so if it was added as the internal "
                                        "standard, name it in the scheme's standard line")})
    return found


def _width_hz(x, y, index, mhz) -> float:
    """A line's full width at half height, Hz: twice the half-width of the side that falls to half its height before
    rising again (a neighbour), or infinity when neither does."""
    top, sides = y[index], []
    for step in (-1, 1):
        at, low = index, top
        while 0 < at < len(y) - 1:
            at += step
            if y[at] <= top / 2:
                sides.append(abs(x[at] - x[index]) * mhz)
                break
            if y[at] > low * 1.02:
                break
            low = min(low, y[at])
    return 2 * min(sides) if sides else float("inf")


def _medium_sides(experiments, scans, offsets) -> list[dict]:
    """``explained`` entries for what the conditioning took away with a medium line (``conditioning``; the scan's
    ``medium``): its two 13C satellites, and its foot, the stretch of ``FOOT_HZ`` either side where the subtraction's
    misfit swings both ways (as positions every ``FOOT_STEP_PPM``, so a multiplet measured there has one inside it).
    The multiplets of the open list are measured on the spectrum itself, which still holds them."""
    from .conditioning import MISFIT_HZ

    found = []
    for experiment in experiments:
        scan, mhz = scans[experiment["id"]], _mhz(experiment)
        if not scan.get("medium") or not mhz:
            continue
        shift = offsets[experiment["id"]]["offset_ppm"].get(_kind(experiment), 0.)
        for number, line in enumerate(scan["medium"]):
            span = 3 * MISFIT_HZ / mhz
            places = [("satellite", ppm) for ppm in line.get("satellites_ppm") or []]
            places += [("foot", ppm) for ppm in np.arange(line["ppm"] - span, line["ppm"] + span + 1e-9, FOOT_STEP_PPM)]
            for index, (what, ppm) in enumerate(places):
                found.append({"experiment_id": experiment["id"], "peak_id": f"{experiment['id']}-medium-{number}-{what}-{index}",
                              "position": [float(ppm)], "corrected": [float(ppm) + shift], "owner": f"{what} of {line['owner']}",
                              "side": what, "parent": [float(line["ppm"]), float(line["ppm"]) + shift],
                              "why": (f"a ¹³C satellite of the {line['owner']} line at {line['ppm']:.2f} ppm, taken away with it"
                                      if what == "satellite" else f"the foot of the {line['owner']} line at {line['ppm']:.2f} ppm")})
    return found


def _small_molecules(experiments, scans, solvent, offsets, taken) -> list[dict]:
    """``explained`` entries for the ``SMALL_MOLECULES``: a 1H line not yet explained, within ``SMALL_PPM`` of one of
    their measured lines, with an HSQC cross-peak at its shift to that C-H's carbon or an HMBC cross-peak to another of
    their carbons (``SMALL_CROSS_PPM``); the cross-peak is explained with it. Each is named by its methyl: the 1H line is
    a singlet (no peak of ``SINGLET_SHARE`` of it ``SINGLET_HZ`` away), its cross-peak in an edited HSQC is positive,
    and one line per spectrum, the nearest (methanol took the four lines of two NCH2 triplets, negative CH2
    cross-peaks, 0.14 to 0.20 ppm from its line). Isopropanol is named by its isopropyl group instead (``_doublet_septet``)."""
    maps = {"HSQC": [], "HMBC": []}
    sample = {}   # an HMBC takes the sample's 1D offsets (it has no anchor of its own)
    for experiment in experiments:
        if _kind(experiment) in ("1H", "13C"):
            sample.setdefault(_kind(experiment), offsets[experiment["id"]]["offset_ppm"].get(_kind(experiment), 0.))
    for experiment in experiments:
        kind = _kind(experiment)
        if kind in maps:
            shift = offsets[experiment["id"]]["offset_ppm"] if kind == "HSQC" else sample
            signed = {peak["id"]: peak.get("magnitude") or 0. for peak in scans[experiment["id"]].get("peaks", []) if "positions" in peak}
            edited = kind == "HSQC" and any(value < 0 for value in signed.values())   # an edited map: CH2 negative
            maps[kind] += [(experiment["id"], peak_id, position, [position[0] + shift.get("1H", 0.), position[1] + shift.get("13C", 0.)])
                           for peak_id, position, _ in _peaks(scans[experiment["id"]]) if len(position) == 2
                           and not (edited and signed.get(peak_id, 0.) < 0)]
    found = []
    for smiles, name in SMALL_MOLECULES:
        lines = measured_lines(smiles, solvent)
        if not lines:
            continue
        if smiles in DOUBLET_SEPTET:
            rows = _doublet_septet(name, lines, experiments, scans, offsets, maps["HSQC"], taken)
            found += rows
            taken = taken | {row["peak_id"] for row in rows}
            continue
        for experiment in experiments:
            if _kind(experiment) != "1H":
                continue
            shift = offsets[experiment["id"]]["offset_ppm"].get("1H", 0.)
            mhz = _mhz(experiment) or 400.
            peaks = _peaks(scans[experiment["id"]])
            chosen = None
            for peak_id, (position,), height in peaks:
                ppm = position + shift
                line = next((line for line in lines["1H"] if abs(ppm - line[0]) <= SMALL_PPM), None)
                if peak_id in taken or line is None or any(
                        SINGLET_HZ[0] <= abs(other[1][0] - position) * mhz <= SINGLET_HZ[1] and other[2] >= SINGLET_SHARE * height
                        for other in peaks if other[0] != peak_id):   # a multiplet's line, not a methyl singlet
                    continue
                attached = [pair[1] for pair in lines["pairs"] if abs(pair[0] - line[0]) < 1e-6]
                others = [carbon[0] for carbon in lines["13C"] if all(abs(carbon[0] - value) > 1e-6 for value in attached)]
                cross = next(((kind, item) for kind, carbons, width in (("HSQC", attached, SMALL_CROSS_PPM[1]), ("HMBC", others, SMALL_CROSS_PPM[2]))
                              for item in maps[kind] if abs(item[3][0] - ppm) <= SMALL_CROSS_PPM[0]
                              and any(abs(item[3][1] - carbon) <= width for carbon in carbons)), None)
                if cross is None:
                    continue
                if chosen is None or abs(ppm - line[0]) < abs(chosen[1] - chosen[2][0]):
                    chosen = (peak_id, ppm, line, position, cross)
            if chosen is not None:   # one line per spectrum: the nearest to its measured shift
                peak_id, ppm, line, position, cross = chosen
                kind, (map_id, cross_id, cross_position, corrected) = cross
                why = (f"{name} {line[1]} (measured at {line[0]:.2f} ppm in this solvent; it moves with the medium), with its {kind} "
                       f"cross-peak at {corrected[0]:.2f} / {corrected[1]:.1f} ppm")
                found.append({"experiment_id": experiment["id"], "peak_id": peak_id, "position": [position], "corrected": [ppm],
                              "owner": name, "why": why})
                if cross_id not in taken:
                    found.append({"experiment_id": map_id, "peak_id": cross_id, "position": list(cross_position), "corrected": corrected,
                                  "owner": name, "why": why})
                taken = taken | {peak_id, cross_id}
    return found


def _doublet_septet(name, lines, experiments, scans, offsets, hsqc, taken) -> list[dict]:
    """``explained`` entries for a small molecule named by its isopropyl group (isopropanol): in a 1H spectrum, a doublet
    (two lines ``ISOPROPYL_HZ`` apart, heights within a factor of 1.5) within ``SMALL_PPM`` of its methyl's measured
    shift and the septet's centre with ``SEPTET_FEWEST`` lines one or two couplings from it (the doublet's within
    ``LINE_HZ``, the centre the tallest) within ``SMALL_PPM`` of its CH's, each with its HSQC cross-peak (``SMALL_CROSS_PPM``). The tallest doublet
    that has all of it, one per spectrum (two lines of 1 % of the methyl's, nearer the table, had its cross-peak too);
    the methyl's rows come first (``list_explained`` reads them)."""
    environment = {item[1]: item[0] for item in lines["1H"]}
    carbon = dict(lines["pairs"])
    if "CH3" not in environment or "CH" not in environment:
        return []
    methyl, methine = environment["CH3"], environment["CH"]
    found = []
    for experiment in experiments:
        if _kind(experiment) != "1H":
            continue
        shift = offsets[experiment["id"]]["offset_ppm"].get("1H", 0.)
        mhz = _mhz(experiment) or 400.
        peaks = [(peak_id, position + shift, position, height) for peak_id, (position,), height in _peaks(scans[experiment["id"]])
                 if peak_id not in taken]

        def cross(ppm, table):   # the HSQC cross-peak of a C-H at ``ppm`` whose carbon is near the table's
            return next((item for item in hsqc if item[1] not in taken and abs(item[3][0] - ppm) <= SMALL_CROSS_PPM[0]
                         and abs(item[3][1] - carbon[table]) <= SMALL_CROSS_PPM[1]), None)

        def septet(coupling):   # (centre, its lines, its cross-peak): the tallest centre with all of it, or None
            best = None
            for centre in peaks:
                if abs(centre[1] - methine) > SMALL_PPM or (best and best[0][3] >= centre[3]):
                    continue
                ring = [peak for step in (-2, -1, 1, 2) for peak in [next((peak for peak in peaks
                        if abs(peak[1] - centre[1] - step * coupling / mhz) * mhz <= LINE_HZ), None)] if peak is not None]
                if len(ring) >= SEPTET_FEWEST and all(peak[3] < centre[3] for peak in ring) and cross(centre[1], methine):
                    best = (centre, sorted(ring + [centre], key=lambda peak: peak[1]), cross(centre[1], methine))
            return best

        doublets = sorted((-min(low[3], high[3]), low, high) for low in peaks for high in peaks   # the tallest first
                          if ISOPROPYL_HZ[0] <= (high[1] - low[1]) * mhz <= ISOPROPYL_HZ[1]
                          and max(low[3], high[3]) <= 1.5 * min(low[3], high[3]) and abs((low[1] + high[1]) / 2 - methyl) <= SMALL_PPM)
        for _, low, high in doublets:
            coupling = (high[1] - low[1]) * mhz
            methyl_cross, ch_lines = cross((low[1] + high[1]) / 2, methyl), septet(coupling)
            if methyl_cross is None or ch_lines is None:
                continue
            ch_cross = ch_lines[2]
            why = (f"{name}: its CH3 doublet (J = {coupling:.1f} Hz) at {(low[1] + high[1]) / 2:.2f} ppm and CH septet at "
                   f"{ch_lines[0][1]:.2f} ppm (measured at {methyl:.2f} and {methine:.2f} ppm in this solvent; they move with the "
                   f"medium), with their HSQC cross-peaks at {methyl_cross[3][0]:.2f} / {methyl_cross[3][1]:.1f} and "
                   f"{ch_cross[3][0]:.2f} / {ch_cross[3][1]:.1f} ppm")
            def one(line):
                return {"experiment_id": experiment["id"], "peak_id": line[0], "position": [line[2]], "corrected": [line[1]],
                        "owner": name, "why": why}

            def two(item):
                return {"experiment_id": item[0], "peak_id": item[1], "position": list(item[2]), "corrected": item[3],
                        "owner": name, "why": why}

            found += [one(low), one(high), two(methyl_cross), *map(one, ch_lines[1]), two(ch_cross)]
            taken = taken | {row["peak_id"] for row in found}
            break
    return found


def _partners(experiments, scans):
    """The 1H shifts at which a COSY (off the diagonal) or an HSQC of the sample has a cross-peak."""
    shifts = []
    for experiment in experiments:
        kind = _kind(experiment)
        for _, position, _ in _peaks(scans[experiment["id"]]) if kind in ("COSY", "HSQC") else ():
            if kind == "HSQC":
                shifts.append(position[0])
            elif abs(position[0] - position[1]) > 0.05:
                shifts += position[:2]
    return shifts


def _solvent_lines(experiment_id, peaks, owned, roles, taken, shift, screen):
    """HSQC cross-peaks at a reaction solvent cross-peak's 13C shift (within ``SOLVENT_F1_PPM``) and under
    ``SOLVENT_SHARE`` of it, that no listed compound predicts there: sidebands of the solvent's strongest lines."""
    solvent = [(peak_id, position, height) for peak_id, position, height in peaks
               if roles.get(owned.get(peak_id, (None,))[0]) == "reaction solvent"]
    predicted = [list(signal)[:2] for row in (screen or {}).get("results", []) for match in [(row.get("patterns") or {}).get(experiment_id) or {}]
                 for signal in [item[0] for item in match.get("assignments", [])] + list(match.get("missing", []))]
    found = []
    for peak_id, position, height in peaks:
        if peak_id in owned or peak_id in taken:
            continue
        parent = next((item for item in solvent if abs(position[1] - item[1][1]) <= SOLVENT_F1_PPM and height < SOLVENT_SHARE * item[2]), None)
        if parent is None or any(abs(position[0] - signal[0]) <= 2 * MATCH_PPM["1H"] and abs(position[1] - signal[1]) <= 2 * MATCH_PPM["13C"]
                                 for signal in predicted):
            continue
        found.append({"experiment_id": experiment_id, "peak_id": peak_id, "position": position,
                      "corrected": [position[0] + shift.get("1H", 0.), position[1] + shift.get("13C", 0.)],
                      "owner": f"artifact of {owned[parent[0]][0]}",
                      "why": f"at the reaction solvent's 13C shift ({parent[1][1]:.1f} ppm), {height / parent[2]:.1%} of its cross-peak, "
                             "and no listed compound predicts a cross-peak there"})
    return found


def _multiplet_lines(multiplet, mhz):
    """The lines of a C-D multiplet ``(centre ppm, lines, coupling Hz)`` at a carbon frequency of ``mhz``."""
    centre, count, coupling_hz = multiplet
    return [centre + (index - (count - 1) / 2) * coupling_hz / mhz for index in range(count)]


def _mhz(experiment):
    """The spectrometer frequency of the spectrum's first axis, MHz (Hz per ppm), or 0 when not recorded."""
    axes = experiment.get("axes") or [{}]
    return float(axes[0].get("frequency_mhz") or 0.)


def _multiplets(name) -> set:
    """The environments of a compound of the measured table whose 1H signal is a multiplet (not a singlet)."""
    from .common_impurities import library

    compound = next((item for item in library()["compounds"] if item["name"] == name), None)
    return {signal["environment"] for signal in (compound or {}).get("signals", [])
            if not str(signal.get("multiplicity") or "s").replace("br", "").strip().startswith("s")}


def line_hydrogens(name, smiles, environments) -> list:
    """The hydrogens behind each of a measured-table compound's 1H lines (``environments``, in the table's order), from
    its structure and labels; None where a label says no count. A position list ("CH2(2,5)", "CH(3,5)") is its positions times the group's hydrogens; a
    bare "CH3" or "CH2" listed once is every such hydrogen of the molecule (n-hexane's CH3: 6, its CH2: 8); "CH2CH3" is
    read from its multiplet in the table (q: 2, t: 3); "ArH" the aromatic C-H hydrogens; a label ending in C(CH3)3 nine; a
    label naming a CH3 without positions (CH3CO, NCH3) three, one ending in CH2 two; CH, OH, NH, HCO one."""
    import re

    from rdkit import Chem
    molecule = Chem.MolFromSmiles(smiles or "")
    if molecule is None:
        return [None] * len(environments)
    carbons = [atom for atom in molecule.GetAtoms() if atom.GetAtomicNum() == 6]
    whole = {"CH3": sum(3 for atom in carbons if atom.GetTotalNumHs() == 3),
             "CH2": sum(2 for atom in carbons if atom.GetTotalNumHs() == 2 and not atom.GetIsAromatic()),
             "ArH": sum(atom.GetTotalNumHs() for atom in carbons if atom.GetIsAromatic())}
    group = {"CH3": 3, "CH2": 2, "CH": 1}
    from .common_impurities import library
    compound = next((item for item in library()["compounds"] if item["name"] == name), None)
    ethyl = [str(signal.get("multiplicity") or "").strip()[:1] for signal in (compound or {}).get("signals", [])
             if signal["environment"] == "CH2CH3"]   # in the table's order, as the lines
    if len(ethyl) != list(environments).count("CH2CH3"):
        ethyl = []
    counts = []
    for environment in environments:
        positions = re.fullmatch(r"(CH3|CH2|CH)\(([\d,]+)\)", environment)
        if positions:
            count = group[positions[1]] * len(positions[2].split(","))
        elif environment in ("CH3", "CH2", "ArH") and (environment == "ArH" or list(environments).count(environment) == 1):
            count = whole[environment]
        elif environment == "CH2CH3":
            count = {"q": 2, "t": 3}.get(ethyl.pop(0)) if ethyl else None
        elif environment.endswith("C(CH3)3"):
            count = 9
        elif "CH3" in environment and "(" not in environment:
            count = 3
        elif environment.endswith("CH2") and "(" not in environment:
            count = 2
        else:
            count = {"CH": 1, "OH": 1, "NH": 1, "HCO": 1}.get(environment)
        counts.append(count)
    return counts


def medium(store, sample_id=None, solvent=None) -> list[dict]:
    """The dominant protio compounds of a tube: ``[{"name", "smiles", "role", "lines": {"1H": [(ppm, environment,
    multiplet, hydrogens)], "13C": [(ppm, environment)]}, "by_size"}]`` (``line_hydrogens``). The scheme's solvents and reagents (the reaction record) whose measured lines the
    tables hold (``knowns.measured_lines``), in the NMR solvent of the sample, but not a solvent its HSQC or 13C shows
    absent (``_solvent_state``, read from the arrays: ``_raw_scans``), and the residual NMR solvent; a solvent or
    reagent the tables do not hold is kept ``by_size`` (its lines are those far taller than the internal standard).
    Ions of salts (Na+, acetate) are left out: their lines, if any, are the comparison's."""
    from rdkit import Chem

    from .processing import normalize_solvent

    if solvent is None:
        experiments = [item for item in store.list("experiment") if sample_id is None or item.get("sample_id") == sample_id]
        solvent = normalize_solvent(next((item.get("solvent") for item in experiments if item.get("solvent")), ""))
    reaction = (store.list("reaction") or [{}])[-1]
    solvents = [key for key in (_canonical(smiles) for smiles in reaction.get("solvents") or []) if key and measured_lines(key, solvent)]
    # a scheme solvent the sample's HSQC or 13C shows absent is not fitted and taken away: its places hold other compounds'
    # lines (the left-over alcohol's CH-OH, a product's cyclobutyl CH2 in an evaporated crude)
    seen = {key for key, state in solvent_states(*_raw_scans(store, sample_id), solvent, solvents).items()
            if state["state"] == "absent"} if solvents else set()
    found = []
    for role, keys in (("solvent", reaction.get("solvents") or []), ("reagent", reaction.get("reagents") or [])):
        for smiles in keys:
            key = _canonical(smiles)
            molecule = Chem.MolFromSmiles(smiles or "")
            if not key or key in seen or molecule is None or any(atom.GetFormalCharge() for atom in molecule.GetAtoms()):
                continue
            seen.add(key)
            lines = measured_lines(key, solvent)
            if lines:
                multiplets = _multiplets(lines["name"])
                found.append({"name": lines["name"], "smiles": key, "role": role, "by_size": False,
                              "lines": {"1H": [[ppm, environment, environment in multiplets, hydrogens] for (ppm, environment, _), hydrogens
                                               in zip(lines.get("1H", []), line_hydrogens(lines["name"], key, [line[1] for line in lines.get("1H", [])]))],
                                        "13C": [[ppm, environment] for ppm, environment, _ in lines.get("13C", [])]}})
            elif any(atom.GetTotalNumHs() for atom in molecule.GetAtoms()):   # a compound without hydrogen has no 1H lines
                found.append({"name": smiles, "smiles": key, "role": role, "by_size": True, "lines": {"1H": [], "13C": []}})
    residual = _residual(solvent)
    if residual:
        carbons = []
        if residual.get("multiplet"):
            centre, count, coupling = residual["multiplet"]   # its lines at a 100.6 MHz carbon frequency, found one by one
            carbons = [[centre + (index - (count - 1) / 2) * coupling / 100.6, "C-D multiplet"] for index in range(count)]
        found.append({"name": residual["name"], "smiles": None, "role": "nmr solvent", "by_size": False,
                      "lines": {"1H": [[ppm, environment] for ppm, environment, _ in residual["1H"]], "13C": carbons}})
    for item in found:   # what the question says of it (consult's section on what the app did to the spectra)
        item["sentence"] = (f"{item['name']} ({item['role']}) is part of the tube's medium: where its lines stand far above everything "
                            "near them they are fitted and taken away with their 13C satellites before peaks are picked")
    return found


def conditioned(store, experiment, **options) -> dict:
    """The picked peaks of a saved 1D 1H or 13C spectrum with the tube's medium taken away (``conditioning``): the
    residual's peaks at the signal-to-noise floor, the medium's lines as peaks of their owners (``"owner"``,
    ``"subtracted"``), ``"medium"`` (the subtracted lines) and ``"hidden_regions"`` ``[(low, high, floor)]``. The same
    peaks the comparison reads, for every other reader (the consultation, the impurity hints). ``options`` go to
    ``spectral_screen.scan_spectrum``. ``experiment``: the record or its id. ``"hidden"`` gives the hidden regions with
    their floors in units of the noise, as the question states them. On a spectrum whose app peaks the chemist cleared,
    the peaks are the chemist's picks and the medium's lines (``screening_workflow.keep_picks``)."""
    from . import conditioning

    if isinstance(experiment, str):
        from .processed_spectra import effective_experiment
        experiment = effective_experiment(store, store.get("experiment", experiment))
    if experiment.get("dimension") != 1 or experiment.get("isotopes") not in (["1H"], ["13C"]):
        return {}
    from copy import deepcopy

    from .models import input_hash
    from .screening_workflow import focus, keep_picks
    given = conditioning.inputs(store, experiment)

    def make():
        axis = store.read_array(experiment["axes"][0]["values_hash"])
        data = store.read_array(experiment["data_hash"])
        result = conditioning.condition_spectrum(store, axis, data, experiment, given)
        scan = conditioning.pick(axis, result, experiment["isotopes"][0], experiment_id=experiment["id"], **options)
        scan["hidden"] = [(low, high, round(floor / scan["noise_sigma"])) for low, high, floor in scan["hidden_regions"]]
        return scan

    key = input_hash({"picked": True, "data": experiment["data_hash"], "axis": experiment["axes"][0]["values_hash"],
                      "id": experiment["id"], "given": given, "options": options})
    scan = deepcopy(conditioning.kept(key, make))   # each caller may change its copy
    picks = focus(store, experiment)
    if picks is not None:   # the chemist cleared the app's peaks here: the chemist's alone, the medium's lines kept
        keep_picks(scan, picks)
    return scan
