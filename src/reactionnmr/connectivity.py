"""The C-H table of one sample, read from its 2D maps with no model: every HSQC cross-peak with its sign, the 1H
signal it stands on, its COSY partners and its HMBC carbons. And the claims of the app's comparison that this table
contradicts.

No chains are formed: on a one-scan COSY of a crude, joining rows through their COSY links ran one chain through the
cyclobutyl CH of one product, a tert-butyl standard and two propyl methyls, because multiplets of different compounds
overlap. Each row lists its partners; following them is the reader's step.

Why (after a real crude): an independent analyst printed each map whole once and found two
n-propyl compounds nobody had drawn by following N-CH2 3.66 / 48.2 to CH2 1.70 / 23.5 to CH3 0.92 / 11.2. The app
had every one of those cross-peaks, but its sheet gave Claude the 1H signals alone, so the two-call mode asked about
other shifts and never named them. The same table shows a claim the data rule out: the comparison credited a
positive (CH or CH3) cross-peak at 3.77 / 67.0 to tetrahydrofuran, which has CH2 carbons only.
"""
from __future__ import annotations

import numpy as np

KIND = "connectivity"          # the table, kept per sample with the store revision it was made at
SPAN_PPM = .02                 # a cross-peak's 1H stands on a signal whose range, widened this much, holds it
ROW_PPM = .02                  # a COSY or HMBC peak this near a row's 1H is that row's (a 600 MHz COSY of 1,024 points: 0.012 ppm a point)
DIAGONAL_PPM = .06             # a COSY maximum this near the diagonal is the diagonal
ONE_BOND_PPM = 1.5             # an HMBC carbon this near the row's own carbon is one-bond leakage, not a partner
MOST_HMBC = 6                  # HMBC carbons said per row, the strongest
MOST_ROWS = 80                 # rows said on the sheet; the rest are counted
PAIR_H, PAIR_C = .35, 8.       # a compound's predicted C-H pair this near a cross-peak can be the one it claims there


def _maps(packet: dict, sample_id: str, store) -> dict:
    """The sample's maps by kind ("HSQC", "COSY", "HMBC"): the packet spectrum of each, the first of its kind. A 1H-15N
    map is none of them: on a real crude's magnitude 1H-15N HMBC the t1 noise of strong lines gave most rows a handful
    of false nitrogens (S/N 8,068 at a methyl's 1.32 ppm), so its nitrogens are left to map_partners and read_map."""
    experiments = {item["id"]: item.get("sample_id") for item in store.list("experiment")}
    found = {}
    for spectrum in packet["spectra"]:
        if len(spectrum["isotopes"]) != 2 or experiments.get(spectrum["experiment_id"]) != sample_id:
            continue
        upper = str(spectrum["kind"]).upper()
        isotopes = tuple(spectrum["isotopes"])
        if isotopes == ("1H", "1H"):
            kind = "COSY" if "COSY" in upper else None
        elif isotopes == ("1H", "13C"):
            kind = "HMBC" if "HMBC" in upper else "HSQC"
        else:
            kind = None
        if kind and kind not in found:
            found[kind] = spectrum
    return found


def _signal(h: float, items: list[dict]) -> dict | None:
    """The 1H signal of the typed table a cross-peak at ``h`` stands on: the one whose range, widened by ``SPAN_PPM``,
    holds it, the nearest center first."""
    held = [item for item in items if min(item["range_ppm"]) - SPAN_PPM <= h <= max(item["range_ppm"]) + SPAN_PPM]
    return min(held, key=lambda item: abs(item["ppm"] - h)) if held else None


def build(store, sample_id: str, packet: dict) -> dict:
    """``{"rows": [{"id", "h", "c", "sign", "kind", "signal", "size", "claimed", "cosy", "hmbc"}], "maps": [kinds read],
    "signed": bool}``; ``{}`` without an HSQC.

    Rows are the HSQC peaks the comparison picked (they carry its assignments); COSY and HMBC are read from the maps
    themselves at five times their noise, ridges and feet left out (``consult_tools._map_peaks``).

    A row's ``sign`` is "+" for CH or CH3 and "-" for CH2. Which sign of the file that is, is the map's own: spectra
    are phased either way round, so it is read from the aromatic cross-peaks, which can only be CH
    (``fragments._edited_sign``). A map that does not say (no aromatic cross-peak, or one sign only) gives no row a
    kind and is not ``signed``; neither has a cross-peak of the CH2 sign in the aromatic region."""
    from . import consult_tools, signal_table
    from .fragments import _edited_sign

    maps = _maps(packet, sample_id, store)
    if "HSQC" not in maps:
        return {}
    table = signal_table.table(store, sample_id) or {}
    items = [item for spectrum in table.get("spectra", []) for item in spectrum.get("items") or []]
    peaks = maps["HSQC"]["peaks"]
    file_sign = lambda peak: 1 if peak["text"].endswith("(+)") else -1 if peak["text"].endswith("(-)") else 0   # noqa: E731
    up = _edited_sign([{"positions": (peak["ppm"], peak["ppm2"]), "intensity": file_sign(peak)}
                       for peak in peaks if file_sign(peak) and peak.get("ppm2") is not None])
    signed = up is not None
    rows = []
    for number, peak in enumerate(sorted(peaks, key=lambda peak: -peak["ppm"]), 1):
        if peak.get("ppm2") is None:
            continue
        aromatic = peak["ppm"] > 6.5 and 100 < peak["ppm2"] < 160
        sign = None if not up or not file_sign(peak) else "+" if file_sign(peak) * up > 0 else None if aromatic else "-"
        item = _signal(peak["ppm"], items)
        rows.append({"id": f"H{number}", "h": peak["ppm"], "c": peak["ppm2"], "sign": sign,
                     "kind": {"+": "CH or CH3", "-": "CH2", None: "C-H"}[sign],
                     "signal": item["id"] if item else None,
                     "size": (f"{item['hydrogens']:.3g} H" if item.get("hydrogens") is not None else
                              f"{100 * (item.get('relative') or 0.):.2g} %") if item else None,
                     "claimed": list(peak.get("assigned") or []), "cosy": [], "hmbc": []})
    within = lambda h, row: abs(h - row["h"]) <= ROW_PPM   # noqa: E731
    if "COSY" in maps:
        # A real COSY cross-peak joins two 1H signals and has its mirror across the diagonal; t1 noise, the tails of tall
        # lines and the empty region above 9 ppm give maxima with neither (a one-scan COSY of a crude gave 17 to 40
        # "partners" per row before this rule).
        x, _, _, found = consult_tools._map_peaks(store, maps["COSY"])
        step = abs(float(x[1] - x[0])) if len(x) > 1 else SPAN_PPM
        places = [(h1, h2) for h1, h2, *_ in found if abs(h1 - h2) > DIAGONAL_PPM]
        across, along = np.array([place[0] for place in places], dtype=float), np.array([place[1] for place in places], dtype=float)
        # one array test per maximum, not a loop through all of them (a crude's COSY: 7,000 maxima, 49 M comparisons)
        mirrored = [(h1, h2) for h1, h2 in places if np.any((np.abs(h1 - along) <= 2 * step) & (np.abs(h2 - across) <= 2 * step))]
        for h1, h2 in mirrored:
            partner_signal = _signal(h2, items)
            if partner_signal is None or _signal(h1, items) is None:
                continue
            ends = [row for row in rows if within(h1, row)], [row for row in rows if within(h2, row)]
            for row in ends[0]:
                for partner in [other["id"] for other in ends[1] if other is not row] or [f"{partner_signal['id']} {h2:.2f} (no carbon)"]:
                    if partner not in row["cosy"]:
                        row["cosy"].append(partner)
    if "HMBC" in maps:
        hmbc = consult_tools._map_peaks(store, maps["HMBC"])[3]
        protons = np.array([peak[0] for peak in hmbc], dtype=float)
        for row in rows:
            near = np.flatnonzero(np.abs(protons - row["h"]) <= ROW_PPM)   # the row's own column first, as an array test
            carbons = sorted(((c, size) for h, c, size, *_ in (hmbc[place] for place in near) if abs(c - row["c"]) > ONE_BOND_PPM),
                             key=lambda pair: -pair[1])
            row["hmbc"] = sorted({round(c, 1) for c, _ in carbons[:MOST_HMBC]}, reverse=True)
    return {"rows": rows, "maps": sorted(maps), "signed": signed}


def partner_shift(partner, rows: list[dict]) -> float | None:
    """The 1H shift of a COSY partner as ``table`` writes it: a row's id ("H10") is that row's 1H, a signal with no
    carbon ("M5 3.42 (no carbon)") names its shift. None where it names neither."""
    words = str(partner).split()
    own = next((row.get("h") for row in rows if words and row.get("id") == words[0]), None)
    for word in [own] if own is not None else words:
        try:
            return float(word)
        except (TypeError, ValueError):
            pass
    return None


TWIN_H, TWIN_C = .03, .6   # an opposite-signed cross-peak this close (or on the same 1H signal) is one peak's lobe


def _sign_judged(atom) -> bool:
    """Whether an edited HSQC's sign says what kind of carbon this is. The editing delay is set for a one-bond C-H
    coupling near 145 Hz (Bruker's CNST2); a carbon whose 1J is much larger comes out with a reduced or inverted sign:
    CH2Cl2 (about 178 Hz) read positive in two real maps, as a CH. Left out: carbons bearing two or more halogens,
    oxygens or nitrogens (CH2Cl2, CHCl3, O-CH-O; 160-210 Hz), sp carbons (alkynes, about 250 Hz) and cyclopropane
    carbons (about 160 Hz). Aromatic CH (about 160 Hz) keep their sign in practice and stay."""
    heavy = sum(1 for other in atom.GetNeighbors() if other.GetSymbol() in ("F", "Cl", "Br", "I", "O", "N"))
    return heavy < 2 and str(atom.GetHybridization()) != "SP" and not atom.IsInRingSize(3)


def sign_classes(smiles: str) -> tuple[set[int], bool]:
    """(the hydrogen counts of the structure's carbons whose sign an edited HSQC can judge (``_sign_judged``), whether
    it has a protonated carbon whose sign it cannot)."""
    from rdkit import Chem
    molecule = Chem.MolFromSmiles(smiles or "")
    if molecule is None:
        return set(), False
    carbons = [atom for atom in molecule.GetAtoms() if atom.GetSymbol() == "C" and atom.GetTotalNumHs()]
    return {atom.GetTotalNumHs() for atom in carbons if _sign_judged(atom)}, any(not _sign_judged(atom) for atom in carbons)


def _twins(rows) -> dict:
    """``{row id: twin row id}``: rows with an opposite-signed row within ``TWIN_C`` in 13C and on the same 1H signal (or
    within ``TWIN_H``). One cross-peak with a lobe of the other sign (DBU's CH2 at 1.95 / 20.8 beside a "+" 2.00 / 20.5;
    a diazomethyl CH at 6.87 / 46.2 "+" and 46.5 "-"): its sign is ambiguous."""
    found = {}
    for row in rows:
        for other in rows:
            if (other is not row and row["sign"] and other["sign"] and row["sign"] != other["sign"] and abs(row["c"] - other["c"]) <= TWIN_C
                    and (abs(row["h"] - other["h"]) <= TWIN_H or row["signal"] and row["signal"] == other["signal"])):
                found.setdefault(row["id"], other["id"])
    return found


def contradictions(store, found: dict, packet: dict, labels: dict) -> list[dict]:
    """Claims of the comparison that the edited HSQC's sign rules out: a cross-peak credited to a compound that has no
    carbon of that kind (a positive peak to a compound of CH2 carbons only, a negative one to a compound without CH2),
    or none of that kind predicted near it (``PAIR_H``, ``PAIR_C``) while a carbon of the other kind is.
    ``[{"label", "name", "row", "why"}]``."""
    from . import consult_tools

    if not found.get("signed"):
        return []
    candidates = {label: candidate for candidate in store.list("candidate") if (label := labels.get(candidate["id"]))}
    pairs, said = {}, []
    twins = _twins(found["rows"])
    for row in found["rows"]:
        for label in row["claimed"]:
            candidate = candidates.get(label)
            if candidate is None or row["sign"] is None or row["id"] in twins:
                continue
            counts, unjudged = sign_classes(candidate.get("smiles"))
            wanted = {1, 3} if row["sign"] == "+" else {2}
            name = candidate.get("name") or candidate.get("smiles") or label
            if unjudged:   # a carbon whose sign says nothing (``_sign_judged``) could be the one at this cross-peak
                continue
            if counts and not counts & wanted:
                said.append({"label": label, "name": name, "row": row["id"],
                             "why": f"{row['h']:.2f} / {row['c']:.1f} is {row['kind']} by its sign, and {name} has "
                                    f"{'no CH or CH3' if row['sign'] == '+' else 'no CH2'} carbon"})
                continue
            if label not in pairs:
                pairs[label] = consult_tools._predicted_pairs(packet, candidate.get("smiles") or "", kinds=True)
            near = [pair for pair in pairs[label] if abs(pair[0] - row["h"]) <= PAIR_H and abs(pair[1] - row["c"]) <= PAIR_C]
            if near and not any(({1, 3} if pair[2] in (1, 3) else {2}) == wanted for pair in near):
                closest = min(near, key=lambda pair: abs(pair[1] - row["c"]))
                said.append({"label": label, "name": name, "row": row["id"],
                             "why": f"{row['h']:.2f} / {row['c']:.1f} is {row['kind']} by its sign; {name}'s carbon predicted there "
                                    f"({closest[0]:.2f} / {closest[1]:.1f}) is {'CH2' if closest[2] == 2 else 'CH or CH3'}"})
    return said


def offers(store, sample_id: str, found: dict) -> list[dict]:
    """Residues of the measured table that the rows show by their carbons (``common_impurities.by_carbons``), in the
    sample's NMR solvent, leaving out what is listed already."""
    from . import common_impurities
    from .knowns import _canonical
    from .processing import normalize_solvent

    solvent = normalize_solvent(next((item.get("solvent") for item in store.list("experiment")
                                      if item.get("sample_id") == sample_id and item.get("solvent")), ""))
    listed = {_canonical(item.get("smiles")) for item in store.list("candidate") if item.get("included", True) and item.get("smiles")}
    return common_impurities.by_carbons(found["rows"], solvent, listed)


def read(store, sample_id: str, packet: dict, labels: dict) -> dict:
    """The table (``build``) with its ``contradictions``, made once per store revision (``KIND``). ``labels``: candidate
    id -> label (``sheet.labels``). Kept per revision and per what it reads of the packet (``_claims``): a workspace
    built before the comparison was saved reads it again once it is (``workspace.add_comparison``), at one revision."""
    claims = _claims(packet)
    kept = (store.list(KIND, id=sample_id) or [None])[-1]
    if kept and kept.get("revision") == store.revision and kept.get("claims") == claims:
        return kept["table"]
    found = build(store, sample_id, packet)
    if found:
        found["contradictions"] = contradictions(store, found, packet, labels)
        twins = _twins(found["rows"])
        residues = {}
        for offer in offers(store, sample_id, dict(found, rows=[row for row in found["rows"] if row["id"] not in twins])):
            for row_id in offer["rows"]:
                residues.setdefault(row_id, []).append(offer["sentence"])
        for row in found["rows"]:   # for the sheet's part 3b (sheet._ch_lines): a residue lookup, an ambiguous sign
            row["residue"] = "; ".join(residues[row["id"]]) if row["id"] in residues else None
            row["twin"] = twins.get(row["id"])
    store.put(KIND, {"id": sample_id, "revision": store.revision, "claims": claims, "table": found})
    return found


def _claims(packet: dict) -> str:
    """A digest of what the table reads of the packet beyond the data: the peaks given a compound and the listed compounds."""
    import hashlib
    import json
    said = [[spectrum.get("experiment_id"), peak.get("ppm"), peak.get("ppm2"), sorted(peak.get("assigned") or [])]
            for spectrum in packet.get("spectra") or [] for peak in spectrum.get("peaks") or [] if peak.get("assigned")]
    said.append(sorted(f"{item.get('label')} {item.get('smiles')} {item.get('word')}" for item in packet.get("listed") or []))
    return hashlib.sha1(json.dumps(said, default=str).encode()).hexdigest()


def lines(found: dict, most: int | None = MOST_ROWS) -> list[str]:
    """The table as the sheet's lines, highest 1H shift first: each row with its signal, sign, partners and who claims
    it; a contradicted claim marked on its row."""
    if not found:
        return ["No HSQC for this sample: no C-H table."]
    against = {(entry["row"], entry["label"]): entry["why"] for entry in found.get("contradictions") or []}

    def said(row):
        claimed = [label + (" CONTRADICTED: " + against[(row["id"], label)] if (row["id"], label) in against else "") for label in row["claimed"]]
        return (f"  {row['id']} {row['h']:.2f} / {row['c']:.1f} {row['kind']}"
                + (f" on {row['signal']} ({row['size']})" if row["signal"] else " on no 1H signal")
                + (f"; COSY {', '.join(row['cosy'])}" if row["cosy"] else "")
                + (f"; HMBC {', '.join(f'{c:g}' for c in row['hmbc'])}" if row["hmbc"] else "")
                + ("; claimed by " + "; ".join(claimed) if claimed else "; unclaimed")
                + (f"; sign ambiguous (an opposite-signed lobe at {row['twin']})" if row.get("twin") else "")
                + (f"; table residue: {row['residue']}" if row.get("residue") else ""))

    rows = sorted(found["rows"], key=lambda row: -row["h"])
    most = most or len(rows)
    return [said(row) for row in rows[:most]] + ([f" and {len(rows) - most} more rows (map_table gives them all)"] if len(rows) > most else [])


def contradiction_lines(found: dict) -> list[str]:
    return [f"  {entry['label']} {entry['name']} at {entry['row']}: {entry['why']}" for entry in (found or {}).get("contradictions") or []]
