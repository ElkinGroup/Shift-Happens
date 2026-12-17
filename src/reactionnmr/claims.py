"""Step 3 of the data-first flow:
on a timepoint with a 1H spectrum alone, each listed compound claims the measured 1H multiplets by signal TYPE and shift
together, and look-alike compounds (isomers) are tested only where their predicted signals differ in type. No model.

Types come from the structure (``first_order.kind``: multiplicity by the n + 1 rule, a singlet included, and the
hydrogens of one predicted peak); the measured multiplets are the typed signal table's items (``signal_table.items_of``:
"M3", "M2.3" for a timepoint's second 1H spectrum).

A predicted peak claims the nearest multiplet within the 1H tolerance whose multiplicity is its own ("type and shift");
two ortho doublets of one para-disubstituted ring may claim one line between them of their summed hydrogens (an AA'BB'
ring seen collapsed, "collapsed"); where the multiplet's type is not readable ("m", "br") or the peak's is not (an
exchanging O-H, a second-order pattern), the nearest multiplet by shift alone ("shift only"). A readable multiplet of
another type is not claimed. A claim by type is **its own type** when no other listed compound (its own forms aside)
predicts a peak there that could give that multiplet: one of the same type, or one whose type is not readable.

A compound with a multiplet of its own type whose areas agree (it has another claimed multiplet, and none of them
holds less per hydrogen than ``RATIO`` below the own one: a signal of a compound cannot be smaller than the compound)
reads ``WORD`` on a 1H-only timepoint. Where two listed isomers predict different types
at one place (a methyl singlet against a doublet; four vicinal neighbours of one CH against three), the multiplet
there is the test, and its outcome is kept for the reason ("its CH3 is a singlet at 1.09; the isomer's is a doublet").

``build`` makes the record inside the comparison (``screen["claims"]``); ``claims`` and ``claimed`` read it.
"""
from __future__ import annotations

METHOD = "claims-by-type-v2"   # v2: symmetry classes of stereo-marked structures (equivalence.ranks); the tall line, not its side line
WORD = "found"         # a signal of its own type with agreeing areas, on a 1H spectrum alone; else "tentative"
RATIO = .3             # a claimed multiplet may hold this much less per hydrogen than the own-type one, and no more
COLLAPSE_PPM = .35     # two predicted ortho doublets of one ring this close may be seen as one line
UNREADABLE = ("m", "br")
EVIDENCE_SNR = 10.     # an item a compound claims stands this many times the noise: the typed table lists every signal from 5
                       # (the noise rule), but a 7.8-times singlet whose area agreed by chance made a published crude's
                       # unreacted Wittig reagent Found; 10 was the multiplets' floor these claims were measured on
RESIDUE_PPM = .025     # a residue-table line (common_impurities.TOLERANCE) this close could give the multiplet
GREASE_PPM = .05       # grease's lines, of any multiplicity, this close: a mixture of chains, its CH3 triplets and CH2
                       # envelope spread over some hundredths of a ppm and read as t, m or br s (always a rival)
FOOT_PPM = .05         # a multiplet this close to the residual NMR solvent's line may be its foot: claimed only when nothing else is
MEDIUM_PPM = .002      # a fitted medium line this close to a multiplet's range holds it (signal_table.CLAIM_PPM)
SIDE_PPM, SIDE_TIMES = .05, 10.   # a line of the same type this close and this many times larger is the signal; the nearer one its side line
PAIR_HZ = 3.5          # a "dd" whose smaller J is this small and matches no predicted coupling may be two doublets (two
                       # diastereomers' same group a few hertz apart: the new reaction's methyls, 2.4 Hz at 600 MHz)
SET_PPM = .05          # a family's sets at one place lie this close (diastereomers' same group: hundredths of a ppm)
ERROR_1H = .15
LIBRARY_PPM = .03      # a member's 1H shifts measured in an earlier analysis (measured_library.WIDTH_PPM)
ERROR_J = .9           # Hz: twice the coupling method's error, the RMS of the right pairing (0.42 pooled) on the carbinol H of menthol
                       # and neomenthol and of cis- and trans-4-tert-butylcyclohexanol against published couplings RECALLED (not
                       # measured here, not fetched); twice, for the line reader's own coupling resolution         # CSP5's typical 1H error: a predicted difference between members decides only past twice this
LETTERS = {1: "d", 2: "t", 3: "q", 4: "quint", 5: "sext", 6: "sept"}
OWN_GROUPS = ("CH3", "CH2", "CH")   # an N-H's or O-H's type is not trusted for its own: exchange broadens and splits it
NAMES = {"s": "singlet", "d": "doublet", "t": "triplet", "q": "quartet", "quint": "quintet", "sext": "sextet", "sept": "septet"}


def claims(store, sample_id) -> dict | None:
    """The timepoint's claims record (see the module), from its saved comparison; None without one."""
    from .screening_workflow import saved_screen
    return (saved_screen(store, sample_id) or {}).get("claims")


def claimed(store, sample_id) -> dict | None:
    """``{item id: [candidate ids]}``: the measured multiplets any listed compound claims, by type, collapsed or by
    shift; None where the timepoint has no claims record (one with an HSQC, 13C or COSY), so a reader falls back."""
    record = claims(store, sample_id)
    return None if record is None or record.get("status") else dict(record.get("claimed") or {})


def _named(multiplicity):
    return NAMES.get(multiplicity, f"{multiplicity} multiplet")


def _group(mol, atoms):
    atom = mol.GetAtomWithIdx(atoms[0])
    return {3: "CH3", 2: "CH2", 1: "CH"}.get(atom.GetTotalNumHs(includeNeighbors=True), "H") if atom.GetSymbol() == "C" else f"{atom.GetSymbol()}-H"


def _predicted(captured, eid, candidate, frequency):
    """[{ppm, atom_ids, kind}] of one compound's predicted 1H peaks on one spectrum; ``kind`` None where unreadable."""
    from rdkit import Chem
    from .assignments import drawn_atoms
    from .comparison import prediction_peaks
    source = (captured["sources_by_experiment"].get(eid) or {}).get(candidate["id"]) or {}
    peaks = prediction_peaks(source.get("bundle", {}).get("resonances", {}).get("1H", []))
    molecule = (captured.get("molecules") or {}).get(candidate.get("molecule_id")) or {}
    mol = Chem.MolFromMolBlock(molecule.get("molblock") or "", removeHs=False) if molecule else None
    placed = []
    for peak in peaks:
        try:
            atoms = drawn_atoms(molecule, peak.get("atom_ids") or []) if mol is not None else []
        except ValueError:
            atoms = []
        placed.append((peak, atoms))
    shifts = {atom: peak["ppm"] for peak, atoms in placed for atom in atoms}
    from . import first_order
    found = []
    for peak, atoms in placed:
        kind = loose = None
        heavy = bool(atoms) and all(mol.GetAtomWithIdx(atom).GetAtomicNum() > 1 for atom in atoms)
        if heavy:
            kind = first_order.kind(mol, atoms, shifts, frequency)
            # without the second-order check: two ring doublets predicted at one shift are an AA'BB' ring that may
            # be seen as one line (only the collapsed claim reads this)
            loose = kind or first_order.kind(mol, atoms, {}, frequency)
        held = {atom: mol.GetAtomWithIdx(atom).GetTotalNumHs(includeNeighbors=True) for atom in atoms} if heavy else {}
        found.append({"ppm": peak["ppm"], "atom_ids": list(peak.get("atom_ids") or []), "kind": kind, "loose": loose, "held": held,
                      "hydrogens": (loose or {}).get("hydrogens") or len(peak.get("atom_ids") or []) or 1,
                      "group": _group(mol, atoms) if heavy else "H"})
    return found


def _items(store, experiment, place):
    """The spectrum's typed items at ``EVIDENCE_SNR`` or more, through the typed signal table's own reader
    (``signal_table.items_of``); their ids are the table's."""
    from .signal_table import items_of
    return [item for item in items_of(store, experiment, place)[0] if (item["snr"] or 0.) >= EVIDENCE_SNR]


def _residues(experiment, listed):
    """[(low, high, multiplicity, name)] of the residue table's 1H lines in the spectrum's solvent, widened by the
    reach that rivals a claim (``RESIDUE_PPM``; grease's ``GREASE_PPM``, any multiplicity, listed or not), the listed
    compounds' own left out (``listed``: their canonical SMILES), and O-H and N-H lines (they move with concentration,
    as ``signal_table``'s residue lookup leaves them out)."""
    from .common_impurities import library
    from .knowns import _canonical
    from .processing import normalize_solvent
    solvent = normalize_solvent(experiment.get("solvent") or (experiment.get("metadata") or {}).get("solvent"))
    found = []
    for compound in library()["compounds"]:
        grease = "grease" in compound["name"].lower()
        if not grease and _canonical(compound["smiles"]) in listed:
            continue
        for signal in compound["signals"]:
            region = signal["regions_ppm"].get(solvent)
            if region and signal["environment"] not in ("OH", "NH"):
                reach = GREASE_PPM if grease else RESIDUE_PPM
                found.append((region[0] - reach, region[1] + reach, "" if grease else str(signal.get("multiplicity") or ""), compound["name"]))
    return found


def _coarse(item):
    """The multiplet's type with its couplings of ``PAIR_HZ`` or less left out (unresolved meta J, or two diastereomers'
    lines read as one dd), or its type where nothing is left out."""
    js = sorted((j for j in item.get("couplings_hz") or [] if j > PAIR_HZ), reverse=True)
    if item["multiplicity"] in UNREADABLE or len(js) == len(item.get("couplings_hz") or []):
        return item["multiplicity"]
    groups = []
    for j in js:
        if groups and abs(groups[-1][-1] - j) <= 1.:
            groups[-1].append(j)
        else:
            groups.append([j])
    return "".join(LETTERS.get(len(group), "m") for group in groups) or "s"


def _fits(item, kind):
    """Whether a measured multiplet is of a predicted type: either reading of each (as read, or coarse)."""
    return bool(kind) and bool({item["multiplicity"], _coarse(item)} & {kind["multiplicity"], kind["coarse"]})


def _line_area(store, experiment, item):
    """The summed Lorentzian areas of the line fit's lines inside a multiplet's range: its own area, without a tall
    neighbour's wing that a window integral takes in (the thiol's 7.20 line beside CHCl3); None without a fit."""
    import math
    from .fragments import line_fit
    if store is None:
        return None
    low, high = item["range_ppm"]
    lines = [line for line in (line_fit(store, experiment) or {}).get("lines", []) if low - .001 <= line["ppm"] <= high + .001]
    return sum(math.pi / 2 * line["height"] * line["width_ppm"] for line in lines) or None


def _feet(experiment) -> list[float]:
    """The residual NMR solvent's 1H lines of the spectrum's solvent (knowns' table)."""
    from .knowns import _residual
    from .processing import normalize_solvent
    solvent = normalize_solvent(experiment.get("solvent") or (experiment.get("metadata") or {}).get("solvent"))
    return [line[0] for line in ((_residual(solvent) or {}).get("1H") or [])]


def _reach(item, ppm):
    low, high = item["range_ppm"]
    return 0. if low <= ppm <= high else min(abs(ppm - low), abs(ppm - high))


def build(store, captured, rows, experiments) -> dict | None:
    """The claims record of one timepoint (see the module) over its 1H ``experiments``; None without a predicted
    1H peak. ``rows`` the comparison's rows (eligible ones claim)."""
    families = captured.get("families") or {}
    formulas = captured.get("formulas") or {}
    tolerance = (captured.get("tolerances") or {}).get("1H", .2)
    eligible = {row["candidate_id"] for row in rows if row.get("eligible")}
    candidates = [candidate for candidate in captured["candidates"] if candidate["id"] in eligible]
    entries = {candidate["id"]: {"candidate_id": candidate["id"], "items": [], "own_type": [], "areas": {"per_h": [], "agree": False},
                                 "tests": [], "basis": "none"} for candidate in candidates}
    claimed, any_peak, runs = {}, False, []
    from .knowns import _canonical
    listed = {_canonical(candidate.get("smiles")) for candidate in candidates if candidate.get("smiles")}
    from .knowns import conditioned
    for place, experiment in enumerate(experiments):
        residues = _residues(experiment, listed)
        feet = _feet(experiment)
        # the medium's lines conditioning fitted (reaction solvent, water, grease), as the typed signal table owns them
        medium = [(line["ppm"], line["owner"]) for line in conditioned(store, experiment).get("medium", [])] if store is not None else []
        eid, frequency = experiment["id"], (experiment.get("axes") or [{}])[0].get("frequency_mhz")
        items = _items(store, experiment, place)
        if not items:
            continue
        predicted = {candidate["id"]: _predicted(captured, eid, candidate, frequency) for candidate in candidates}
        any_peak = any_peak or any(predicted.values())
        for identifier, peaks in predicted.items():
            taken = {}
            for index, peak in enumerate(peaks):
                # a multiplet on the residual solvent's foot comes last: the thiol's 7.20 singlet, not CHCl3's foot at 7.22
                near = sorted((item for item in items if _reach(item, peak["ppm"]) <= tolerance),
                              key=lambda item: (any(abs(item["ppm"] - ppm) <= FOOT_PPM for ppm in feet), _reach(item, peak["ppm"])))
                kind, how, chosen, hydrogens = peak["kind"], None, None, peak["hydrogens"]
                if kind:
                    chosen = next((item for item in near if _fits(item, kind)), None)
                    if chosen is not None:
                        # The nearest line of the type may be a side line of the signal itself: an aldehyde singlet at
                        # 10.032 has spinning sidebands 12 Hz either side at a twentieth of its area, the prediction
                        # said 10.00, and the amount was read on the sideband (0.03 where the signal gives about 6).
                        # A line of the same type within SIDE_PPM, in reach too and SIDE_TIMES larger, is the signal.
                        taller = [other for other in near if other is not chosen and _fits(other, kind)
                                  and abs(other["ppm"] - chosen["ppm"]) <= SIDE_PPM
                                  and (other.get("area") or 0.) >= SIDE_TIMES * (chosen.get("area") or 0.) > 0.]
                        chosen = max(taller, key=lambda other: other["area"], default=chosen)
                    how = "type and shift" if chosen else None
                if chosen is None and _ortho(peak):   # an AA'BB' ring seen as one line: its ring doublets together
                    ring = [other for other in peaks if _ortho(other) and abs(other["ppm"] - peak["ppm"]) <= COLLAPSE_PPM]
                    if len(ring) > 1:
                        low, high = min(other["ppm"] for other in ring), max(other["ppm"] for other in ring)
                        chosen = next((item for item in near if item["multiplicity"] in ("s", *UNREADABLE)
                                       and low - tolerance / 2 <= item["ppm"] <= high + tolerance / 2), None)
                        if chosen:
                            atoms = {atom: count for other in ring for atom, count in other["held"].items()}
                            kind, how, hydrogens = peak["loose"], "collapsed", sum(atoms.values()) or hydrogens
                if chosen is None:   # the fallback: shift alone, where a type cannot be read
                    chosen = next((item for item in near if not kind or item["multiplicity"] in UNREADABLE), None)
                    how = "shift only" if chosen else None
                if chosen is None or chosen["id"] in taken:
                    continue
                taken[chosen["id"]] = {"experiment_id": eid, "item": chosen["id"], "ppm": round(chosen["ppm"], 4), "how": how,
                                       "multiplicity": chosen["multiplicity"],
                                       "predicted": {"ppm": peak["ppm"], "multiplicity": (kind or {}).get("multiplicity"),
                                                     "hydrogens": hydrogens, "atom_ids": peak["atom_ids"]},
                                       "group": peak["group"], "area": chosen["area"], "line_area": _line_area(store, experiment, chosen),
                                       "own": False, "shared_with": []}
            entries[identifier]["items"] += taken.values()
        # who else could give each claimed multiplet: another compound's peak there of that type, or of no readable type
        for identifier, entry in entries.items():
            mine = families.get(identifier, identifier)
            for claim in entry["items"]:
                if claim["experiment_id"] != eid:
                    continue
                item = next(item for item in items if item["id"] == claim["item"])
                claimed.setdefault(claim["item"], []).append(identifier)
                rivals = [other for other, peaks in predicted.items() if other != identifier and families.get(other, other) != mine
                          and any(_reach(item, peak["ppm"]) <= tolerance and _could_give(peak, item) for peak in peaks)]
                # a common residue's line there of that type could give it too (grease's 0.88 triplet, CH2Cl2's 5.30 singlet)
                residue = next((name for low, high, shape, name in residues if low <= item["ppm"] <= high
                                and (not shape or shape == item["multiplicity"] or item["multiplicity"] in UNREADABLE)), None) or next(
                    (owner for ppm, owner in medium if item["range_ppm"][0] - MEDIUM_PPM <= ppm <= item["range_ppm"][1] + MEDIUM_PPM), None)
                claim["shared_with"], claim["residue"] = rivals, residue
                claim["own"] = (claim["how"] in ("type and shift", "collapsed") and not rivals and residue is None
                                and claim["group"] in OWN_GROUPS)
        _tests(entries, predicted, items, tolerance, families, formulas)
        runs.append((experiment, items, predicted))
    if not any_peak:
        return None
    for entry in entries.values():
        per = {claim["item"]: claim["area"] / claim["predicted"]["hydrogens"] for claim in entry["items"] if claim["area"]}
        entry["areas"]["per_h"] = [round(value, 6) for value in per.values()]
        own = [claim["item"] for claim in entry["items"] if claim["own"] and claim["item"] in per]
        # a compound's signals hold at least its own per hydrogen (overlap only adds), so the own one is not above the
        # middle of the others by more than RATIO (the median, so one wrong claim does not decide), and one other
        # signal of it holds the same per hydrogen within RATIO (a second signal that stands for the same amount)
        agree = [item for item in own if len(per) > 1 and per[item] * (1 - RATIO) <= _median([value for key, value in per.items() if key != item])
                 and any((1 - RATIO) * per[item] <= value <= per[item] / (1 - RATIO) for key, value in per.items() if key != item)]
        # nothing else of it to weigh: a signal of its own type, its areas not compared (Possibly, never Found)
        alone = [item for item in own if not any(key != item for key in per)]
        entry["own_type"] = own
        entry["areas"]["agree"] = bool(agree)
        entry["basis"] = "own type" if agree else "own type, areas not compared" if alone else "shared" if entry["items"] else "none"
    found = _families(store, candidates, runs, entries, claimed, tolerance, captured)
    for family in found:
        for member in family["members"]:
            entries[member["member_id"]]["family"] = dict({key: family[key] for key in ("family_id", "name", "sets", "split", "assigned", "would_settle", "couplings")},
                                                          labels={one["member_id"]: one["label"] for one in family["members"]})
    return {"method": METHOD, "word": WORD, "compounds": list(entries.values()), "claimed": claimed, "families": found}


def _could_give(peak, item):
    """Whether another compound's predicted peak could be the measured multiplet: of its type or coarse type; of no
    readable type, except that a peak known to couple (its reading without the second-order check has couplings: a
    ring CH2 whose two hydrogens are predicted apart) never gives a singlet; or the multiplet's own type is unread."""
    if item["multiplicity"] in UNREADABLE:
        return True
    if peak["kind"]:
        return _fits(item, peak["kind"])
    return not (item["multiplicity"] == "s" and peak["loose"] and peak["loose"]["couplings_hz"])


def _parts(store, experiment, item):
    """A "dd" read off two doublets a few hertz apart: [(lines, area), (lines, area)], the larger first, from the line
    fit's own lines (lines 1 and 3 one doublet, 2 and 4 the other); None where it is not four lines of that shape."""
    from .fragments import line_fit
    js = sorted(item.get("couplings_hz") or [])
    if item["multiplicity"] != "dd" or len(js) != 2 or js[0] > PAIR_HZ or store is None:
        return None
    fit = line_fit(store, experiment) or {}
    low, high = item["range_ppm"]
    lines = sorted((line for line in fit.get("lines", []) if low - .002 <= line["ppm"] <= high + .002), key=lambda line: line["ppm"])
    if len(lines) != 4:
        return None

    def area(line):
        return line.get("area") or line["height"] * line.get("width_ppm", line.get("width", 1.))
    pairs = [([lines[0]["ppm"], lines[2]["ppm"]], area(lines[0]) + area(lines[2])), ([lines[1]["ppm"], lines[3]["ppm"]], area(lines[1]) + area(lines[3]))]
    return sorted(pairs, key=lambda pair: -pair[1])


def _families(store, candidates, runs, entries, claimed, tolerance, captured=None):
    """The diastereomer families among the listed compounds (``diastereomers``): each family's members, the sets of
    signals each one diastereomer's own (``sets``, member None until a test assigns one), what the family shares, and
    the tests."""
    by_family = {}
    for candidate in candidates:
        if candidate.get("family_id"):
            by_family.setdefault(candidate["family_id"], []).append(candidate)
    found = []
    for family_id, members in by_family.items():
        if len(members) < 2 or not runs:
            continue
        experiment, items, predicted = runs[0]
        ids = [member["id"] for member in members]
        # a line a residue or the medium holds is no set; grease is a rival to a compound's own signal, but never the owner
        # of a resolved pattern (the new reaction's tallest item, two methyl doublets, lies within its reach)
        held = {claim["item"]: claim.get("residue") for member in ids for claim in entries[member]["items"]
                if claim.get("residue") and "grease" not in claim["residue"].lower()}
        places, tests, seen, coupling_places = [], [], set(), []
        for peak in predicted.get(ids[0], []):
            atoms = frozenset(peak["held"])
            if not peak["kind"] or atoms in seen:   # CSP5 lists each hydrogen apart: one place per group of atoms
                continue
            seen.add(atoms)
            counterparts = {ids[0]: peak}
            for other in ids[1:]:
                twin = min((twin for twin in predicted.get(other, []) if twin["kind"] and twin["group"] == peak["group"]
                            and twin["hydrogens"] == peak["hydrogens"] and abs(twin["ppm"] - peak["ppm"]) <= tolerance),
                           key=lambda twin: abs(twin["ppm"] - peak["ppm"]), default=None)
                if twin is not None:
                    counterparts[other] = twin
            if len(counterparts) < 2:
                continue
            typed = sorted({item["id"]: item for item in items for twin in counterparts.values()
                            if _reach(item, twin["ppm"]) <= tolerance and _fits(item, twin["kind"]) and not held.get(item["id"])}.values(),
                           key=lambda item: item["ppm"])
            if typed:   # the cluster nearest the members' predicted shift: another compound's line further off is no set
                middle = sum(twin["ppm"] for twin in counterparts.values()) / len(counterparts)
                nearest = min(typed, key=lambda item: abs(item["ppm"] - middle))
                typed = [item for item in typed if abs(item["ppm"] - nearest["ppm"]) <= SET_PPM]
            parts = []
            if len(typed) == 1 and _parts(store, experiment, typed[0]):
                parts = [{"item": typed[0]["id"], "lines": lines, "area": area} for lines, area in _parts(store, experiment, typed[0])]
            elif 2 <= len(typed) <= len(ids):
                parts = sorted(({"item": item["id"], "lines": None, "area": item["area"] or 0.} for item in typed), key=lambda part: -part["area"])
            spread = max(twin["ppm"] for twin in counterparts.values()) - min(twin["ppm"] for twin in counterparts.values())
            places.append({"group": peak["group"], "ppm": peak["ppm"], "parts": parts, "spread": spread, "typed": [item["id"] for item in typed],
                           "at": {member: twin["ppm"] for member, twin in counterparts.items()}})
            if peak["group"] == "CH":
                coupling_places.append((peak, counterparts, typed, parts))
            if parts:
                decides = spread > 2 * ERROR_1H
                tests.append({"kind": "1H shift", "members": list(counterparts), "outcome": None,
                              "text": f"the members' {peak['group']} are predicted {spread:.3f} ppm apart, " + (
                                  "past twice the predictor's error, but one 1H difference alone is not taken as an assignment" if decides else
                                  f"well within the predictor's 1H error (about {ERROR_1H} ppm): this does not say which set is which")})
        resolved = [place for place in places if place["parts"]]
        count = max((len(place["parts"]) for place in resolved), default=0)
        sets = [{"set_id": f"S{index + 1}", "items": [place["parts"][index]["item"] for place in resolved if index < len(place["parts"])],
                 "parts": [dict(place["parts"][index], group=place["group"]) for place in resolved if index < len(place["parts"])],
                 "member": None, "evidence": "", "by_type": True} for index in range(count)]
        library = _library_test(captured, experiment, members, places, sets, items)
        if library:
            tests.append(library)
        couplings = _coupling_test(captured, members, coupling_places, sets, store) if not library or not library["outcome"] else None
        if couplings:
            tests.append({"kind": "couplings", "members": ids, "outcome": None if couplings["outcome"] != "assigned" else couplings["pairing"],
                          "text": couplings["text"]})
        in_sets = {item for one in sets for item in one["items"]}
        family_items = {claim["item"]: claim for member in ids for claim in entries[member]["items"]}
        shared = sorted(item for item in family_items if item not in in_sets)
        total = sum(sum(part["area"] for part in one["parts"]) for one in sets) or None
        split = [round(sum(part["area"] for part in one["parts"]) / total, 2) for one in sets] if total else []
        flat = (store.get("candidate", family_id) or {}) if store is not None else {}
        name = flat.get("name") or family_id
        labels = {member["id"]: (member.get("name") or "").rsplit(", ", 1)[-1] for member in members}
        from .diastereomers import open_centres
        found.append({"family_id": family_id, "name": name, "smiles_flat": flat.get("smiles"), "stereocentres": len(open_centres(flat.get("smiles"))),
                      "members": [{"member_id": member["id"], "smiles": member.get("smiles"), "label": labels[member["id"]]} for member in members],
                      "sets": sets, "shared": shared, "split": split,
                      "items": {item: {"predicted_hydrogens": claim["predicted"]["hydrogens"], "how": claim["how"],
                                       "also_claimed_by": [other for other in claimed.get(item, []) if other not in ids]}
                                for item, claim in family_items.items()},
                      "tests": tests, "couplings": couplings, "assigned": any(one["member"] for one in sets),
                      "would_settle": "a NOESY or ROESY spectrum (which groups share a face of the ring)" if all(
                          label in ("cis", "trans") for label in labels.values()) else "a NOESY or ROESY spectrum"})
    return found


def _library_test(captured, experiment, members, places, sets, items):
    """Which set is which member by a member's 1H shifts measured in an earlier analysis (``measured_library``): with
    exactly one member measured, the set at its measured shifts (within ``LIBRARY_PPM``) is that member's, the other
    set the other member's. None where no member has a library entry."""
    sources = ((captured or {}).get("sources_by_experiment") or {}).get(experiment["id"]) or {}
    measured = [member for member in members if (sources.get(member["id"]) or {}).get("library_entry")]
    if not measured:
        return None
    labels = {member["id"]: (member.get("name") or "").rsplit(", ", 1)[-1] for member in members}
    where = {item["id"]: item["ppm"] for item in items}
    if len(measured) != 1 or len(sets) < 2:
        return {"kind": "library", "members": [member["id"] for member in measured], "outcome": None,
                "text": f"{', '.join(labels[member['id']] for member in measured)} measured in an earlier analysis; "
                        + ("both members are: the shift test decides" if len(measured) > 1 else "only one set of signals is resolved")}
    known = measured[0]["id"]
    votes = {}
    for place in places:
        if not place["parts"] or known not in place["at"]:
            continue
        for index, part in enumerate(place["parts"]):
            at = sum(part["lines"]) / len(part["lines"]) if part.get("lines") else where.get(part["item"])
            if at is not None and abs(at - place["at"][known]) <= LIBRARY_PPM:
                votes[index] = votes.get(index, 0) + 1
    if len(votes) != 1:
        return {"kind": "library", "members": [known], "outcome": None,
                "text": f"{labels[known]} measured in an earlier analysis, but its shifts match {'no' if not votes else 'more than one'} set here"}
    index = next(iter(votes))
    others = [member["id"] for member in members if member["id"] != known]
    sets[index].update(member=known, evidence=f"its shifts were measured for {labels[known]} in an earlier analysis")
    if len(sets) == 2 and len(others) == 1:
        sets[1 - index].update(member=others[0], evidence=f"the other set, {labels[known]}'s being measured")
    return {"kind": "library", "members": [known], "outcome": {sets[index]["set_id"]: known},
            "text": f"by a library entry: {labels[known]}'s 1H shifts, measured in an earlier analysis, are those of set {sets[index]['set_id']}"}


def _coupling_test(captured, members, places, sets, store=None):
    """Which set is which member by the couplings of a ring CH (``couplings``): the members' predicted couplings for the
    place where they differ most, the measured couplings of each set's multiplet there, and the pairing; a set's member
    is filled only when the best pairing beats the swapped one by more than ``ERROR_J``. ``store``: where the predicted
    couplings are kept (``couplings.kept``)."""
    from . import couplings
    if not captured or not places:
        return None
    by_id = {member["id"]: member for member in members}
    molecules = captured.get("molecules") or {}
    best = None
    for peak, counterparts, typed, parts in places:
        predicted = {}
        for member_id, twin in counterparts.items():
            molecule = molecules.get(by_id[member_id].get("molecule_id")) or {}
            atoms = list(twin["held"])
            if molecule.get("molblock") and atoms:
                predicted[member_id] = list(couplings.kept(store, molecule["molblock"], atoms[0]))
        if len(predicted) < 2 or not all(predicted.values()):
            continue
        spread = max(couplings.distance(a, b) for a in predicted.values() for b in predicted.values())
        if best is None or spread > best[0]:
            best = (spread, peak, predicted, typed, parts)
    if best is None:
        return None
    spread, peak, predicted, typed, parts = best
    # each set's multiplet at that place: the set's own item there, or the one multiplet both share (no set of its own)
    in_place = {part["item"] for part in parts}
    measured = {one["set_id"]: next((item["couplings_hz"] for item in typed if item["id"] == part["item"]), [])
                for one in sets for part in one["parts"] if part["item"] in in_place}
    measured = {key: sorted(js, reverse=True) for key, js in measured.items() if js}
    labels = {member["id"]: (member.get("name") or "").rsplit(", ", 1)[-1] for member in members}
    shared = [item for item in typed if item["id"] not in in_place and item.get("couplings_hz")]
    record = {"proton": f"{peak['group']} near {peak['ppm']:.2f} ppm",
              "predicted": {key: {"label": labels[key], "j_hz": js, "large": couplings.large(js)} for key, js in predicted.items()},
              "measured": {key: {"item": next(part["item"] for one in sets if one["set_id"] == key for part in one["parts"] if part["item"] in in_place),
                                 "j_hz": js, "large": couplings.large(js)} for key, js in measured.items()},
              "error": ERROR_J}
    said = "; ".join(f"{labels[key]} {', '.join(f'{j:.1f}' for j in js)} Hz" for key, js in predicted.items())
    if not measured:
        one = shared[0] if shared else None
        record.update(pairing={}, rms={}, margin=None, outcome="not assigned",
                      text=(f"its {peak['group']} near {peak['ppm']:.2f} ppm is predicted {said}"
                            + (f"; one multiplet ({one['id']}, {', '.join(f'{j:.1f}' for j in one['couplings_hz'])} Hz) holds both, so it cannot say which is which"
                               if one else "; no multiplet of it is resolved here") + "; a NOESY or ROESY would"))
        return record
    result = couplings.pair(predicted, measured, ERROR_J)
    record.update(result)
    if result["outcome"] == "assigned":
        for one in sets:
            if one["set_id"] in result["pairing"]:
                one["member"] = result["pairing"][one["set_id"]]
                one["evidence"] = f"its {peak['group']} couplings ({', '.join(f'{j:.1f}' for j in measured[one['set_id']])} Hz) match {labels[one['member']]}'s"
        record["text"] = (f"by the couplings of its {peak['group']} near {peak['ppm']:.2f} ppm (predicted {said}): the pairing fits by "
                          f"{result['margin']:.1f} Hz RMS better than the swapped one, past the method's error of {ERROR_J} Hz")
    else:
        record["text"] = (f"its {peak['group']} near {peak['ppm']:.2f} ppm is predicted {said}; the measured couplings fit one pairing only "
                          f"{(result['margin'] or 0):.1f} Hz better than the other, within the method's error of {ERROR_J} Hz; a NOESY or ROESY would decide")
    return record


def family_sentence(family) -> str:
    """What a member's reason adds: how many sets its family shows, their split, and that nothing here assigns them."""
    sets, split = family.get("sets") or [], family.get("split") or []
    if not sets:
        return (f"It is one of the diastereomers of {family['name']}; their signals are not resolved apart here, so which is "
                f"there is not assigned: {family['would_settle']} would tell them apart.")
    shares = ":".join(f"{round(100 * share)}" for share in split)
    couplings = family.get("couplings") or {}
    if family.get("assigned"):
        named = ", ".join(f"{(family.get('labels') or {}).get(one['member'], 'one member')} {round(100 * share)} %"
                          for one, share in zip(sets, split) if one.get("member"))
        why = couplings.get("text") if couplings.get("outcome") == "assigned" else next((one["evidence"] for one in sets if one.get("evidence")), "")
        return f"Its diastereomers show as {len(sets)} sets of signals, assigned {named}: {why}."
    detail = f" By the couplings, {couplings['text']}." if couplings.get("text") else f" {family['would_settle'][0].upper()}{family['would_settle'][1:]} would."
    return (f"The diastereomers of {family['name']} show as {len(sets)} sets of signals, {shares}, not assigned: no spectrum here "
            f"tells which is which.{detail}")


def _ortho(peak):
    loose = peak["loose"]
    return bool(loose) and loose["multiplicity"] == "d" and loose["j_ranges"][0][0] >= 6.5 and loose["j_ranges"][0][1] <= 9.5


def _median(values):
    ordered = sorted(values)
    return ordered[len(ordered) // 2] if ordered else 0.


def _tests(entries, predicted, items, tolerance, families, formulas):
    """Where two listed isomers predict different readable types for one group (a methyl singlet against a doublet,
    four vicinal neighbours of a CH against three), each member is looked for at its own predicted shift by its type:
    ``seen`` {member: item id or None}, ``outcome`` the members whose type is there (both, one or none)."""
    ids = list(predicted)
    for index, a in enumerate(ids):
        for b in ids[index + 1:]:
            if families.get(a, a) == families.get(b, b) or not formulas.get(a) or (formulas.get(a) or {}).get("formula") != (formulas.get(b) or {}).get("formula"):
                continue
            for peak in predicted[a]:
                other = min((other for other in predicted[b] if other["kind"] and other["group"] == peak["group"]
                             and other["hydrogens"] == peak["hydrogens"] and abs(other["ppm"] - peak["ppm"]) <= tolerance),
                            key=lambda other: abs(other["ppm"] - peak["ppm"]), default=None)
                if not peak["kind"] or other is None or other["kind"]["multiplicity"] == peak["kind"]["multiplicity"]:
                    continue
                placed = {a: peak, b: other}
                seen = {}
                for who, mine in placed.items():
                    types = (mine["kind"]["multiplicity"], mine["kind"]["coarse"])
                    found = min((item for item in items if item["multiplicity"] in types and _reach(item, mine["ppm"]) <= tolerance),
                                key=lambda item: _reach(item, mine["ppm"]), default=None)
                    seen[who] = found["id"] if found else None
                test = {"members": [a, b], "place": f"{peak['group']} near {peak['ppm']:.2f} ppm",
                        "expected": {who: f"{mine['kind']['multiplicity']}, {mine['hydrogens']} H" for who, mine in placed.items()},
                        "seen": seen, "outcome": [who for who in (a, b) if seen[who]],
                        "types": {who: mine["kind"]["multiplicity"] for who, mine in placed.items()}, "group": peak["group"]}
                if not any(t["members"] == test["members"] and t["seen"] == test["seen"] for t in entries[a]["tests"]):
                    entries[a]["tests"].append(test)
                    entries[b]["tests"].append(test)


def reason(entry, names=None) -> str:
    """The sentence a compound's word gives when a multiplet of its own type decides it (``basis`` "own type", or
    "own type, areas not compared")."""
    claim = next(claim for claim in entry["items"] if claim["item"] in entry["own_type"])
    mine = entry["candidate_id"]
    won = next((test for test in entry["tests"] if test["seen"].get(mine) == claim["item"]), None)
    h, at = claim["predicted"]["hydrogens"], f"{claim['ppm']:.2f} ppm"
    if claim["how"] == "collapsed":
        said = f"Its ring CH ({h} H), two ortho doublets seen as one line at {at}, is a type no other listed compound predicts there"
    elif won:
        rival = next(who for who in won["members"] if who != mine)
        said = f"Its {claim['group']} {_named(claim['multiplicity'])} at {at} ({h} H) is its own type: the isomer's is a {_named(won['types'][rival])}"
    else:
        said = f"Its {claim['group']} {_named(claim['multiplicity'])} at {at} ({h} H) is a type no other listed compound predicts there"
    return said + ("; its other signals agree in area." if entry["basis"] == "own type"
                   else "; no other signal of it has an area to compare.")
