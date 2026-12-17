"""Fragments the spectra establish on their own, and which listed compounds contain them.

Established evidence is direct observation only: an HSQC/HMQC cross-peak puts a hydrogen on a carbon
(an edited HSQC's sign separates CH2 from CH and CH3), a COSY cross-peak couples two hydrogens, and a
resolved first-order multiplet gives J values whose size limits where its hydrogen can sit. Linked
through shared proton shifts, these form fragments. Shown apart, as suggestions only: two multiplets
sharing a J without a COSY peak, and HMBC correlations (two or three bonds, not known which). The 13C
satellites of a multiplet are left out.

A fragment is explained by a compound when its predicted shifts and its bonds can hold every node and
link at once. A fragment no listed compound explains points at a compound missing from the list; a
compound lacking a fragment is not contradicted, since another compound in the mixture may hold it.
"""
from __future__ import annotations

import math
from functools import lru_cache

METHOD = "observed-fragments-v1"
H_MATCH_PPM = .03      # one proton signal seen in two spectra
J_MATCH_HZ = .3        # one coupling seen in two multiplets
SHIFT_REACH = (.45, 3.0)   # predicted vs observed 1H / 13C: three nominal prediction errors (PATTERN_UNITS)
MOST_SUGGESTIONS = 12


def j_classes(j_hz, h_ppm):
    """Where a hydrogen with this coupling can sit; an empty set places no limit.

    Only couplings at an sp2 hydrogen (5-8.5 ppm) are read. Trans alkene 11-18.5 Hz and cis alkene
    5-14 Hz overlap on purpose (methyl (Z)-cinnamate couples at 12.6 Hz); aromatic ortho 6-10 Hz,
    meta 1-3.5 Hz. At other shifts a J says nothing about position here.
    """
    j, found = abs(float(j_hz)), set()
    if not 5. <= h_ppm <= 8.5:
        return found
    if 11. <= j <= 18.5:
        found.add("trans CH=CH")
    if 5. <= j <= 14.:
        found.add("cis CH=CH")
    if h_ppm >= 6.2 and 6. <= j <= 10.:
        found.add("aromatic ortho")
    if h_ppm >= 6.2 and 1. <= j <= 3.5:
        found.add("aromatic meta")
    return found


def _unique(nodes, h_ppm, reach):
    """The node this proton shift belongs to: the nearest within reach, when it is at least twice as close as the next."""
    near = sorted((abs(node["h"] - h_ppm), index) for index, node in enumerate(nodes) if abs(node["h"] - h_ppm) <= reach)
    if not near or (len(near) > 1 and near[1][0] < 2 * near[0][0] + 1e-9):
        return None
    return nodes[near[0][1]]


def _edited_sign(peaks):
    """The sign of CH and CH3 peaks in an edited HSQC (+1 or -1), or None when the map does not say.

    Spectra are phased either way round, so the sign is read from the data: an aromatic cross-peak
    (1H above 6.5 ppm, 13C 100-160 ppm) can only be a CH, and peaks of the other sign are then CH2.
    Without aromatic peaks, or without peaks of both signs (an unedited map), nothing is labelled. A map whose
    signs cannot be read (magnitude, or out of phase: ``signs_usable`` False from ``scan_hc``) is not given here.
    """
    aromatic = [peak["intensity"] for peak in peaks if peak["positions"][0] > 6.5 and 100 < peak["positions"][1] < 160]
    if not aromatic:
        return None
    sign = 1 if sum(value > 0 for value in aromatic) >= len(aromatic) / 2 else -1
    return sign if any(peak["intensity"] * sign < 0 for peak in peaks) else None


def satellites(multiplets):
    """Ids of the multiplets that are 13C satellites of another: a pair of small copies placed symmetrically about it.

    Each copy has the parent's pattern and couplings and under 2% of its integral; the pair's midpoint lies
    within 0.003 ppm of the parent. No spectrometer frequency is needed, so the C-H coupling is not checked.
    """
    found = set()
    for parent in multiplets:
        size = parent.get("integral") or 0.
        copies = [row for row in multiplets if row is not parent and row["category"] == parent["category"]
                  and len(row["couplings_hz"]) == len(parent["couplings_hz"])
                  and all(abs(a - b) <= J_MATCH_HZ for a, b in zip(sorted(row["couplings_hz"]), sorted(parent["couplings_hz"])))
                  and 0 < (row.get("integral") or 0.) < .02 * size]
        for low in copies:
            for high in copies:
                if low["ppm"] < parent["ppm"] < high["ppm"] and abs((low["ppm"] + high["ppm"]) / 2 - parent["ppm"]) <= .003:
                    found.update((low["id"], high["id"]))
    return found


def observe(scans, multiplets, residual=None):
    """Nodes, established links, fragments and suggestions from one sample's spectra.

    ``scans`` are the screen's scans (HSQC/HMQC/HMBC from ``scan_hc``, COSY from ``scan_cosy``);
    ``multiplets`` are qualified multiplet rows of its 1H spectrum; ``residual`` is the
    residual-solvent (H, C) cross-peak, left out.
    """
    links, suggestions = [], []
    nodes = [{"h": peak["positions"][0], "c": peak["positions"][1], "hydrogens": hydrogens, "evidence": [scan["kind"]]}
             for scan, peak, hydrogens in _hsqc_nodes(scans, residual)]
    copies = satellites(multiplets)
    for row in multiplets:
        if not row.get("support_eligible") or row.get("id") in copies:   # only resolved first-order patterns, no 13C satellites
            continue
        node = _unique(nodes, row["ppm"], H_MATCH_PPM)
        if node is None:
            node = {"h": row["ppm"], "c": None, "hydrogens": None, "evidence": []}
            nodes.append(node)
        node.update(pattern=row["category"], couplings_hz=sorted({round(abs(j), 1) for j in row["couplings_hz"]}, reverse=True))
        node["classes"] = [sorted(j_classes(j, row["ppm"])) for j in node["couplings_hz"]]
        node["evidence"].append("1H multiplet")
    for scan in scans:
        if scan.get("kind") != "COSY":
            continue
        for peak in scan["peaks"]:
            low, high = sorted(peak["positions"])
            ends = []
            for h_ppm in (high, low):
                node = _unique(nodes, h_ppm, H_MATCH_PPM)
                if node is None and not any(abs(other["h"] - h_ppm) <= H_MATCH_PPM for other in nodes):
                    node = {"h": h_ppm, "c": None, "hydrogens": None, "evidence": ["COSY"]}
                    nodes.append(node)
                ends.append(node)
            if all(ends) and ends[0] is not ends[1]:
                pair = sorted((nodes.index(ends[0]), nodes.index(ends[1])))
                if pair not in links:
                    links.append(pair)
    for index, node in enumerate(nodes):
        node["id"] = index
    resolved = [node for node in nodes if node.get("couplings_hz")]
    for a, first in enumerate(resolved):   # a shared J without a COSY peak: a suggestion only
        for second in resolved[a + 1:]:
            shared = [j for j in first["couplings_hz"] if any(abs(j - k) <= J_MATCH_HZ for k in second["couplings_hz"])]
            if shared and sorted((first["id"], second["id"])) not in links:
                suggestions.append({"kind": "shared J", "text": f"{first['h']:.2f} and {second['h']:.2f} ppm share J = "
                                    f"{shared[0]:.1f} Hz but no COSY peak links them; they may be coupled to each other."})
    for scan in scans:
        if scan.get("kind") == "HMBC":
            for peak in scan["peaks"]:
                node = _unique(nodes, peak["positions"][0], H_MATCH_PPM)
                if node is not None:
                    suggestions.append({"kind": "HMBC", "text": f"The H at {node['h']:.2f} ppm is two or three bonds from a "
                                        f"carbon at {peak['positions'][1]:.1f} ppm (HMBC)."})
    fragments = []
    for component in _components(len(nodes), links):
        members = [nodes[index] for index in component]
        if len(members) > 1 or any(any(classes) for node in members for classes in node.get("classes", [])):
            fragments.append({"nodes": [node["id"] for node in members],
                              "links": [pair for pair in links if pair[0] in component]})
    fragments.sort(key=lambda fragment: -max(nodes[index]["h"] for index in fragment["nodes"]))
    for number, fragment in enumerate(fragments, 1):
        fragment["id"] = f"F{number}"
        fragment["text"] = describe(fragment, nodes)
    return {"method": METHOD, "nodes": nodes, "links": links, "fragments": fragments,
            "suggestions": suggestions[:MOST_SUGGESTIONS], "more_suggestions": max(0, len(suggestions) - MOST_SUGGESTIONS)}


def _components(count, links):
    parent = list(range(count))

    def root(index):
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    for a, b in links:
        parent[root(a)] = root(b)
    groups = {}
    for index in range(count):
        groups.setdefault(root(index), []).append(index)
    return [sorted(group) for group in groups.values()]


def _node_text(node):
    where = f"{node['h']:.2f}" + (f"/{node['c']:.1f}" if node["c"] is not None else "") + " ppm"
    parts = [node["hydrogens"]] if node.get("hydrogens") else []
    if node.get("couplings_hz"):
        parts.append(f"{node['pattern']}, J = " + ", ".join(f"{j:.1f}" for j in node["couplings_hz"]) + " Hz")
        places = sorted({name for classes in node["classes"] for name in classes})
        if places:
            parts.append(" or ".join(places))
    return where + (f" ({'; '.join(parts)})" if parts else "")


def describe(fragment, nodes):
    """The fragment as words: each hydrogen, then which are coupled (COSY)."""
    text = "; ".join(_node_text(nodes[index]) for index in fragment["nodes"])
    if fragment["links"]:
        text += ". COSY: " + ", ".join(f"{nodes[a]['h']:.2f}–{nodes[b]['h']:.2f}" for a, b in fragment["links"])
    return text + "."


@lru_cache(maxsize=512)
def _structure(molblock, atom_ids):
    """(molecule with H and 2D coordinates, atom ID -> index, protonated carbons) for a saved structure."""
    from rdkit import Chem
    from rdkit.Chem import AllChem

    mol = Chem.MolFromMolBlock(molblock or "", removeHs=False)
    if mol is None or len(atom_ids) != mol.GetNumAtoms():
        return None
    expanded = Chem.AddHs(mol)
    AllChem.Compute2DCoords(expanded)   # keeps the double-bond geometry the structure specifies
    lookup = {identifier: index for index, identifier in enumerate(atom_ids)}
    for index in range(mol.GetNumAtoms(), expanded.GetNumAtoms()):
        parent = expanded.GetAtomWithIdx(index).GetNeighbors()[0].GetIdx()
        lookup[f"{atom_ids[parent]}:generated-H-{index}"] = index
    carbons = [atom.GetIdx() for atom in expanded.GetAtoms() if atom.GetAtomicNum() == 6 and atom.GetTotalNumHs(includeNeighbors=True)]
    return expanded, lookup, tuple(carbons)


def _side(mol, a, b, x):
    """Which side of the line a-b the atom x lies on, from 2D coordinates."""
    position = mol.GetConformer().GetAtomPosition
    pa, pb, px = position(a), position(b), position(x)
    return math.copysign(1., (pb.x - pa.x) * (px.y - pa.y) - (pb.y - pa.y) * (px.x - pa.x))


def places(mol, carbon):
    """Every J class (``j_classes``) a hydrogen on this carbon could show."""
    from rdkit import Chem

    atom, found = mol.GetAtomWithIdx(carbon), set()
    hydrogens = [n.GetIdx() for n in atom.GetNeighbors() if n.GetAtomicNum() == 1]
    if atom.GetIsAromatic():
        for neighbour in atom.GetNeighbors():
            if neighbour.GetIsAromatic() and neighbour.GetTotalNumHs(includeNeighbors=True):
                found.add("aromatic ortho")
            for further in neighbour.GetNeighbors():
                if further.GetIdx() != carbon and further.GetIsAromatic() and neighbour.GetIsAromatic() \
                        and further.GetTotalNumHs(includeNeighbors=True) and further.GetAtomicNum() == 6:
                    found.add("aromatic meta")
        return found
    for bond in atom.GetBonds():
        partner = bond.GetOtherAtom(atom)
        if bond.GetBondType() != Chem.BondType.DOUBLE or partner.GetAtomicNum() != 6:
            continue
        across = [n.GetIdx() for n in partner.GetNeighbors() if n.GetAtomicNum() == 1]
        if not hydrogens or not across:
            continue
        if bond.GetStereo() == Chem.BondStereo.STEREONONE and not bond.IsInRing() and len(hydrogens) == 1 and len(across) == 1 \
                and atom.GetDegree() == 3 and partner.GetDegree() == 3:
            found.update(("cis CH=CH", "trans CH=CH"))   # geometry not specified
            continue
        for h in hydrogens:
            for other in across:
                same = _side(mol, carbon, partner.GetIdx(), h) == _side(mol, carbon, partner.GetIdx(), other)
                found.add("cis CH=CH" if same else "trans CH=CH")
    return found


def _sites(molecule, source):
    """Protonated carbons of a compound with their predicted shifts: (index, H, C, hydrogens, J classes)."""
    built = _structure(molecule.get("molblock", ""), tuple(molecule.get("atom_ids") or ()))
    if built is None:
        return None, None
    mol, lookup, carbons = built
    resonances = source.get("bundle", {}).get("resonances", {})
    proton, carbon = {}, {}
    for row in resonances.get("1H", []):
        for identifier in row.get("atom_ids", []):
            if identifier in lookup and isinstance(row.get("shift_ppm"), (int, float)):
                parent = mol.GetAtomWithIdx(lookup[identifier]).GetNeighbors()[0].GetIdx()
                proton.setdefault(parent, []).append(row["shift_ppm"])
    for row in resonances.get("13C", []):
        for identifier in row.get("atom_ids", []):
            if identifier in lookup and isinstance(row.get("shift_ppm"), (int, float)):
                carbon[lookup[identifier]] = row["shift_ppm"]
    sites = []
    for index in carbons:
        if index in proton:
            count = mol.GetAtomWithIdx(index).GetTotalNumHs(includeNeighbors=True)
            sites.append((index, sum(proton[index]) / len(proton[index]), carbon.get(index), count, places(mol, index)))
    return mol, sites


def _fits(node, site):
    index, h, c, count, available = site
    if node.get("hydrogens") == "CH2" and count != 2 or node.get("hydrogens") == "CH or CH3" and count == 2:
        return False
    if any(classes and not (set(classes) & available) for classes in node.get("classes", [])):
        return False
    if abs(node["h"] - h) > SHIFT_REACH[0]:
        return False
    return not (node["c"] is not None and c is not None and abs(node["c"] - c) > SHIFT_REACH[1])


def contains(fragment, nodes, mol, sites):
    """An assignment of the fragment's nodes to the compound's protonated carbons that keeps every COSY link, or None.

    A COSY link needs the two carbons within two bonds (two- to four-bond H-H coupling); a carbon can
    hold as many nodes as it has hydrogens, so the two protons of a CH2 may both be nodes.
    """
    from rdkit import Chem

    if mol is None or not sites:
        return None
    distance = Chem.GetDistanceMatrix(mol)
    order = sorted(fragment["nodes"], key=lambda index: -sum(index in pair for pair in fragment["links"]))
    options = {index: [site for site in sites if _fits(nodes[index], site)] for index in order}
    chosen, used = {}, {}

    def place(position):
        if position == len(order):
            return True
        index = order[position]
        for site in options[index]:
            if used.get(site[0], 0) >= site[3]:
                continue
            if any(other in chosen and distance[site[0], chosen[other][0]] > 2
                   for pair in fragment["links"] if index in pair for other in pair if other != index):
                continue
            chosen[index] = site
            used[site[0]] = used.get(site[0], 0) + 1
            if place(position + 1):
                return True
            del chosen[index]
            used[site[0]] -= 1
        return False

    return {index: site[0] for index, site in chosen.items()} if place(0) else None


def explain(observed, candidates, sources, molecules):
    """For each fragment, the listed compounds whose predicted shifts and bonds hold it; and per compound, its fragments.

    ``sources`` maps candidate id to the prediction used; compounds without one are left unchecked.
    """
    by_fragment = {fragment["id"]: [] for fragment in observed["fragments"]}
    by_candidate, unchecked = {}, []
    for candidate in candidates:
        source = sources.get(candidate["id"])
        molecule = molecules.get(candidate.get("molecule_id"))
        if not source or not molecule or not candidate.get("included", True):
            unchecked.append(candidate["id"])
            continue
        mol, sites = _sites(molecule, source)
        for fragment in observed["fragments"]:
            if contains(fragment, observed["nodes"], mol, sites):
                by_fragment[fragment["id"]].append(candidate["id"])
                by_candidate.setdefault(candidate["id"], []).append(fragment["id"])
    return {"by_fragment": by_fragment, "by_candidate": by_candidate, "unchecked": unchecked,
            "unexplained": [fragment["id"] for fragment in observed["fragments"] if not by_fragment[fragment["id"]]]}


def candidate_text(info, candidate_id):
    """One sentence for a compound's details: which established fragments it holds; empty when there are none to check."""
    if not info or not info.get("fragments") or candidate_id in info.get("unchecked", []):
        return ""
    held = info.get("by_candidate", {}).get(candidate_id, [])
    total = len(info["fragments"])
    if not held:
        return f"Holds none of the {total} fragments the spectra establish (another compound may hold them)."
    return f"Holds {', '.join(held)} of the {total} fragments the spectra establish."


# ---- the open signals read as an analyst reads them: spin systems, named fragments -------------------------------
# The analysis builds a structure from fragments when nothing listed explains the signals. What follows goes
# further than ``observe``, which keeps to direct observations: hydrogens are counted from integrals and from their
# neighbors' multiplicities, and shifts say what an open valence points to.

OPEN_METHOD = "open-fragments-v1"
INTEGRAL_RATIO = .2     # integrals of one spin system agree with whole numbers of hydrogens this closely
SAME_CARBON_PPM = .4    # an HMBC carbon this close to a cross-peak's carbon, or to another HMBC carbon, is that carbon
TWIN_PPM = .2           # two CH2 cross-peaks whose carbons are this close are the two hydrogens of one CH2
ALDEHYDE_PPM = (9.3, 10.6)   # 1H range of an aldehyde hydrogen
METHYL_REACH = (4.2, 62.)    # a CH/CH3 cross-peak can be a methyl group up to this 1H and 13C shift (O-CH3 at the limit)
COUNTS = (1, 2, 3, 6, 9)
LETTERS = {"d": 1, "t": 2, "q": 3, "quint": 4, "sext": 5, "sept": 6}
ORTHO_HZ, META_HZ = (6., 10.), (1., 3.5)   # as ``j_classes``
RINGS = {"HXXXXX": "pentasubstituted benzene ring", "HHXXXX": "1,2,3,4-tetrasubstituted benzene ring",
         "HXHXXX": "1,2,3,5-tetrasubstituted benzene ring", "HXXHXX": "1,2,4,5-tetrasubstituted benzene ring",
         "HHHXXX": "1,2,3-trisubstituted benzene ring", "HHXHXX": "1,2,4-trisubstituted benzene ring",
         "HXHXHX": "1,3,5-trisubstituted benzene ring", "HHHHXX": "ortho-disubstituted benzene ring",
         "HHHXHX": "meta-disubstituted benzene ring", "HHXHHX": "para-disubstituted benzene ring",
         "HHHHHX": "monosubstituted phenyl", "HHHHHH": "benzene"}
CHAINS = {"*C": "methyl", "*CC": "ethyl", "*CCC": "n-propyl", "*CCCC": "n-butyl", "*C(C)C": "isopropyl",
          "*C(C)(C)C": "tert-butyl", "*C*": "CH2 group", "*C(*)*": "CH group (one hydrogen)", "*CC*": "X–CH2–CH2–Y", "*CCC*": "X–CH2–CH2–CH2–Y",
          "*C=C": "vinyl", "*C=C*": "1,2-disubstituted alkene", "*C(*)=C": "1,1-disubstituted alkene", "*C=O": "aldehyde"}


def _couplings(row):
    """[(J, neighbors)] of a first-order multiplet: a 7.4 Hz triplet has two neighbors with that coupling."""
    import re

    js, found = sorted((abs(j) for j in row.get("couplings_hz") or []), reverse=True), []
    for letter in re.findall("quint|sext|sept|d|t|q", row.get("category") or ""):
        count = LETTERS[letter]
        if len(js) < count:
            return []
        found.append((sum(js[:count]) / count, count))
        js = js[count:]
    return found if not js else []


def _hsqc_nodes(scans, residual=None):
    """(scan, peak, hydrogens) for every HSQC/HMQC cross-peak: "CH2" or "CH or CH3" from an edited map's sign
    (``_edited_sign``), else None. ``residual``: the residual-solvent (H, C) cross-peak, left out."""
    for scan in scans:
        if scan.get("kind") not in ("HSQC", "HMQC"):
            continue
        peaks = [peak for peak in scan["peaks"] if not (residual and abs(peak["positions"][0] - residual[0]) <= .06
                                                        and abs(peak["positions"][1] - residual[1]) <= 1.)]
        edited = _edited_sign(peaks) if scan["kind"] == "HSQC" and scan.get("signs_usable", True) else None
        for peak in peaks:
            aromatic = peak["positions"][0] > 6.5 and 100 < peak["positions"][1] < 160   # cannot be a CH2
            yield scan, peak, (None if edited is None else "CH or CH3" if peak["intensity"] * edited > 0
                               else None if aromatic else "CH2")


def signals(multiplets, scans, residual=None):
    """The hydrogens the spectra show, one node each, for ``spin_systems``.

    A node is an HSQC/HMQC cross-peak (its carbon, and CH2 against CH/CH3 from an edited map) with the 1H multiplet
    at its proton shift, or a 1H multiplet with no cross-peak. ``multiplets`` are rows as ``multiplets.read`` gives
    them, each with ``integral``; broad lines ("br") and lines above 10.6 ppm without a carbon (acid and N-H
    hydrogens) are left out. Of the multiplets within ``H_MATCH_PPM`` of a cross-peak (the 1D and 2D scales differ by
    about 0.01 ppm) it takes the one three times larger than the others, else the clearly nearest; a multiplet with cross-peaks to
    two carbons belongs to neither, since its pattern and integral are a sum. Two cross-peaks at one place whose
    signs differ, and a CH2 sign above 6 ppm, say nothing about the hydrogens: such a line is a carbon with a large
    one-bond coupling (a diazo CH, CH2Cl2), for which the editing fails. Two CH2 cross-peaks on one carbon are the
    two hydrogens of that CH2 (``twin``). The widest HMBC map gives each node the carbons two or three bonds away
    (``hmbc``); a narrower one can show a carbonyl carbon aliased to a false shift.
    """
    nodes = []
    for scan, peak, hydrogens in sorted(_hsqc_nodes(scans, residual), key=lambda item: -abs(item[1]["intensity"])):
        h, c = peak["positions"]
        same = next((node for node in nodes if abs(node["h"] - h) <= .015 and abs(node["c"] - c) <= SAME_CARBON_PPM), None)
        if same is not None:   # the other lobe of a distorted line
            same["hydrogens"] = same["hydrogens"] if same["hydrogens"] == hydrogens else None
            continue
        nodes.append({"h": h, "c": c, "hydrogens": None if hydrogens == "CH2" and h > 6. else hydrogens, "pattern": None,
                      "couplings": [], "area": None, "hmbc": [], "claimed": list(peak.get("claimed") or []),
                      "signals": [{"experiment_id": scan.get("experiment_id"), "ppm": h, "ppm2": c}]})
    under = {}
    for index, node in enumerate(nodes):
        near = sorted((max(0., min(row["range_ppm"]) - node["h"], node["h"] - max(row["range_ppm"])), place)
                      for place, row in enumerate(multiplets) if row["category"] != "br")
        near = [item for item in near if item[0] <= H_MATCH_PPM]
        if not near:
            continue
        sizes = sorted(((multiplets[place].get("integral") or 0., place) for _, place in near), reverse=True)
        if len(near) == 1 or sizes[0][0] >= 3 * sizes[1][0]:   # a small multiplet beside the one the cross-peak stands for
            under.setdefault(sizes[0][1], []).append(index)
        elif near[1][0] > 2 * near[0][0] + 1e-9:
            under.setdefault(near[0][1], []).append(index)
    for place, row in enumerate(multiplets):
        if row["category"] == "br":
            continue
        held = under.get(place, [])
        if len(held) > 1:
            for index in held:
                nodes[index]["overlapped"] = True
            continue
        if held:
            node = nodes[held[0]]
        elif row["ppm"] > ALDEHYDE_PPM[1]:
            continue
        else:
            node = {"h": row["ppm"], "c": None, "hydrogens": None, "hmbc": [], "claimed": [], "signals": []}
            nodes.append(node)
        node.update(h=row["ppm"], pattern=row["category"], couplings=_couplings(row), area=row.get("integral"),
                    sextet_inner=bool(row.get("sextet_inner")), claimed=node["claimed"] + list(row.get("claimed") or []))
        node["signals"].append({"experiment_id": row.get("experiment_id"), "ppm": row["ppm"], "ppm2": None})
    for index, node in enumerate(nodes):
        node["id"] = index
    for a, first in enumerate(nodes):
        for second in nodes[a + 1:]:
            if first["hydrogens"] == second["hydrogens"] == "CH2" and abs(first["c"] - second["c"]) <= TWIN_PPM:
                first["twin"], second["twin"] = second["id"], first["id"]
    maps = [scan for scan in scans if scan.get("kind") == "HMBC"]
    if maps:
        widest = max(maps, key=lambda scan: abs(scan["ranges_ppm"][1][1] - scan["ranges_ppm"][1][0]) if scan.get("ranges_ppm") else 0.)
        for peak in widest["peaks"]:
            node = _unique(nodes, peak["positions"][0], H_MATCH_PPM)
            if node is not None and not any(abs(peak["positions"][1] - carbon) <= SAME_CARBON_PPM for carbon in node["hmbc"]):
                node["hmbc"].append(peak["positions"][1])
                node["signals"].append({"experiment_id": widest.get("experiment_id"), "ppm": peak["positions"][0], "ppm2": peak["positions"][1]})
    return nodes


def _kind(node):
    """"aldehyde", "aromatic", "alkene" or "alkyl", from the node's shifts and couplings."""
    h, c = node["h"], node["c"]
    largest = max((j for j, _ in node["couplings"]), default=0.)
    if ALDEHYDE_PPM[0] <= h <= ALDEHYDE_PPM[1] and (c is None or c >= 180):
        return "aldehyde"
    if c is not None:
        return "alkyl" if c < 105 else "alkene" if h < 6.2 or node["hydrogens"] == "CH2" or largest > 11. else "aromatic"
    if h >= 6.2:
        return "alkene" if largest > 11. else "aromatic"
    return "alkene" if h >= 5.6 or h >= 4.6 and largest >= 9.5 else "alkyl"


def _allowed(node):
    """The hydrogen counts a node can stand for."""
    kind = _kind(node)
    if kind == "aldehyde" or "twin" in node:
        return (1,)
    if kind == "aromatic":
        return (1, 2, 3, 5)   # 2 and more: positions a ring's symmetry makes equal, or an unresolved multiplet
    if node["hydrogens"] == "CH2":
        return (2,)
    if kind == "alkene":
        return (1, 2)
    if node["c"] is not None and (node["h"] > METHYL_REACH[0] or node["c"] > METHYL_REACH[1]):
        return (1, 2) if node["hydrogens"] is None else (1,)   # no methyl group lies there
    return (1, 3, 6, 9) if node["hydrogens"] == "CH or CH3" else COUNTS


def _filled(index, nodes, partners, counts, tolerance, strict=False):
    """How a node's couplings are met by its coupled partners: ``(groups filled exactly, [(J, hydrogens missing)])``.

    A first-order multiplet with n neighbors at one coupling is filled when the partners that show the same coupling
    (or no resolved pattern) carry n hydrogens between them. Four lines in 1:2:2:1 are three or five neighbors. In an
    aromatic ring a coupling is filled by any partner: symmetry makes one doublet stand for two hydrogens. ``strict``
    (links made from equal couplings alone): every partner must take part and none may bring more hydrogens than the
    multiplet has lines for, else the count is -1.
    """
    from itertools import product

    node, groups = nodes[index], nodes[index]["couplings"]
    if not groups:
        return (-1 if strict and partners else 0), []
    ring = _kind(node) == "aromatic"
    wanted = [(5, 3) if node.get("sextet_inner") and count == 3 else (count,) for _, count in groups]
    options = [[g for g, (j, _) in enumerate(groups) if not nodes[p]["couplings"] or any(abs(j - k) <= tolerance for k, _ in nodes[p]["couplings"])]
               + ([] if strict else [None]) for p in partners]
    best = None
    for choice in product(*options) if len(partners) <= 6 else ():
        sums = [sum((1 if ring else counts.get(p) or 0) for p, g in zip(partners, choice) if g == place) for place in range(len(groups))]
        if strict and not ring and any(total > max(want) for total, want in zip(sums, wanted)):
            continue
        hits = [total > 0 if ring else total in want for total, want in zip(sums, wanted)]
        key = (sum(hits), -sum(g is not None for g in choice))
        if best is None or key > best[0]:
            best = (key, [(groups[place][0], None if ring or total > max(want) else max(want) - total)
                          for place, (total, want, hit) in enumerate(zip(sums, wanted, hits)) if not hit])
    if best is None:
        return (-1 if strict else 0), [(j, None if ring else count) for j, count in groups]
    return best[0][0], best[1]


def _readings(members, nodes):
    """Every reading of a group's integrals as whole numbers of hydrogens: ``(counts, area of one hydrogen, members
    that fit)``. Each member with an integral is tried as each count its node allows; the other integrals then take
    the nearest allowed count within ``INTEGRAL_RATIO``. A member that fits none keeps the count its cross-peak fixes."""
    fixed = {i: _allowed(nodes[i])[0] for i in members if len(_allowed(nodes[i])) == 1}
    measured = [i for i in members if nodes[i].get("area") and not nodes[i].get("overlapped")]
    seen = set()
    for first in measured:
        for count in _allowed(nodes[first]):
            unit, counts, fitted = nodes[first]["area"] / count, dict(fixed), []
            for i in measured:
                ratio = nodes[i]["area"] / unit
                fit = min(_allowed(nodes[i]), key=lambda value: abs(ratio - value) / value)
                if abs(ratio - fit) <= INTEGRAL_RATIO * fit:
                    counts[i] = fit
                    fitted.append(i)
            key = tuple(sorted(counts.items()))
            if key not in seen:
                seen.add(key)
                yield counts, sum(nodes[i]["area"] for i in fitted) / sum(counts[i] for i in fitted), fitted
    if not measured:
        yield fixed, None, []


def _counted(members, nodes, links, tolerance):
    """Hydrogen counts for one group of coupled nodes: ``(counts, area of one hydrogen)``. Of the readings of its
    integrals (``_readings``), kept: the one that fits the most members, then fills the most couplings
    (``_filled``), then needs the fewest hydrogens."""
    partners = {i: [b if a == i else a for a, b in links if i in (a, b)] for i in members}
    best = None
    for counts, unit, fitted in _readings(members, nodes):
        key = (len(fitted), sum(_filled(i, nodes, partners[i], counts, tolerance)[0] for i in members), -sum(counts.values()))
        if best is None or key > best[0]:
            best = (key, counts, unit)
    return best[1], best[2]


MOST_LINKS = 10   # equal-coupling links tried in every combination for one reading of the integrals; a more crowded reading is skipped


def _exact(nodes, candidates, tolerance):
    """The equal-coupling links that stand, for a sample with no COSY spectrum.

    Within a group joined by candidate links, every reading of the integrals and every set of links is tried; a set
    stands only when every coupling of every multiplet in it is filled exactly by its partners (a chain whose next
    CH2 is hidden is therefore not read). Kept: the set that fills the most couplings, then has the fewest links. Its nodes are then set aside and
    the rest of the group is tried again, so two compounds whose couplings happen to agree are read one at a time.
    """
    from itertools import combinations

    kept, candidates = [], list(candidates)
    while candidates:
        members = next(group for group in _components(len(nodes), candidates) if len(group) > 1)
        inside = [pair for pair in candidates if pair[0] in members]
        candidates = [pair for pair in candidates if pair not in inside]
        best = ((0,), [])
        for counts, _, fitted in _readings(members, nodes):
            usable = [pair for pair in inside if pair[0] in fitted and pair[1] in fitted]
            if len(usable) > MOST_LINKS:
                continue
            for size in range(1, len(usable) + 1):
                for subset in combinations(usable, size):
                    touched = {i for pair in subset for i in pair}
                    scores = [_filled(i, nodes, [b if a == i else a for a, b in subset if i in (a, b)], counts, tolerance, True)[0]
                              for i in touched]
                    key = (sum(scores), -size, -sum(counts[i] for i in touched))
                    if all(score == len(nodes[i]["couplings"]) for score, i in zip(scores, touched)) and key > best[0]:
                        best = (key, list(subset))
        kept += best[1]
        used = {i for pair in best[1] for i in pair}
        candidates += [pair for pair in inside if used and pair[0] not in used and pair[1] not in used]
    return kept


def _carbon_owner(nodes, carbon):
    """The node whose cross-peak carbon an HMBC carbon is, or None: none within ``SAME_CARBON_PPM``, or more than one
    carbon there (two compounds often share a carbon shift, and one of them would be tied to the wrong system)."""
    near = [node for node in nodes if node["c"] is not None and abs(node["c"] - carbon) <= SAME_CARBON_PPM]
    first = min(near, key=lambda node: abs(node["c"] - carbon), default=None)
    return first if first is not None and all(node is first or node.get("twin") == first["id"] for node in near) else None


def spin_systems(nodes, scans=(), tolerance_hz=J_MATCH_HZ):
    """Groups of coupled hydrogens among ``signals`` nodes, with their hydrogen counts.

    Two nodes are linked by a COSY cross-peak (each end the node clearly nearest within ``H_MATCH_PPM``). Only when
    the sample has no COSY spectrum are they linked by a coupling of equal size (within ``tolerance_hz``: the
    digital resolution, at least ``J_MATCH_HZ``), and then only where the multiplicities and integrals agree
    (``_exact``): two multiplets with equal J but integrals in no such ratio are not one system. Returns
    ``[{"nodes", "links": [[a, b, "COSY" or "shared J"]], "counts", "unit" (area of one hydrogen, or None), "open":
    {node: [(J, hydrogens of a neighbor that is not seen, or None)]}}]``.
    """
    from itertools import combinations

    cosy = [scan for scan in scans if scan.get("kind") == "COSY"]
    links = {}
    for scan in cosy:
        for peak in scan["peaks"]:
            ends = [_unique(nodes, ppm, H_MATCH_PPM) for ppm in peak["positions"]]
            if all(end is not None for end in ends) and ends[0] is not ends[1]:
                links.setdefault(tuple(sorted((ends[0]["id"], ends[1]["id"]))), "COSY")
    if not cosy:
        shared = [(first["id"], second["id"]) for first, second in combinations(nodes, 2)
                  if any(abs(j - k) <= tolerance_hz for j, _ in first["couplings"] for k, _ in second["couplings"])
                  and (_kind(first) == "aromatic") == (_kind(second) == "aromatic")]   # no such coupling joins a ring and a chain
        links.update({pair: "shared J" for pair in _exact(nodes, shared, tolerance_hz)})
    systems = []
    for members in _components(len(nodes), list(links)):
        inside = [pair for pair in links if pair[0] in members]
        counts, unit = _counted(members, nodes, inside, tolerance_hz)
        if len(members) == 1 and len(_allowed(nodes[members[0]])) > 1:
            counts, unit = {}, None
        partners = {i: [b if a == i else a for a, b in inside if i in (a, b)] for i in members}
        left = {i: _filled(i, nodes, partners[i], counts, tolerance_hz)[1] for i in members}
        systems.append({"nodes": members, "links": [[a, b, links[(a, b)]] for a, b in inside], "counts": counts, "unit": unit,
                        "open": {i: groups for i, groups in left.items() if groups}, "pinned": False})
    # Systems the HMBC ties together are one compound: they take the largest area of one hydrogen that most of them
    # can be read with (an aldehyde hydrogen or a CH2 fixes it; two ring doublets alone could be 1 H or 2 H each).
    home = {i: place for place, system in enumerate(systems) for i in system["nodes"]}
    tied = {tuple(sorted((home[node["id"]], home[other["id"]]))) for node in nodes for carbon in node["hmbc"]
            for other in [_carbon_owner(nodes, carbon)] if other is not None and home[other["id"]] != home[node["id"]]}
    for group in _components(len(systems), sorted(tied)):
        options = {place: [item for item in _readings(systems[place]["nodes"], nodes) if item[1]] for place in group}
        units = [unit for place in group for _, unit, _ in options[place]]
        if len(group) < 2 or not units:
            continue

        def fits(place, unit):
            return [item for item in options[place] if abs(item[1] / unit - 1) <= INTEGRAL_RATIO]

        common = max(units, key=lambda unit: (sum(bool(fits(place, unit)) for place in group), unit))
        for place in group:
            if fits(place, common):
                counts, unit, _ = max(fits(place, common), key=lambda item: len(item[2]))
                systems[place].update(counts=counts, unit=unit, pinned=True)
    return systems


def _ring(members, nodes, system, tolerance):
    """The benzene substitution patterns (keys of ``RINGS``) that hold these aromatic hydrogens.

    Each node stands for one ring position, or two when it counts two hydrogens; with an unresolved multiplet among
    them no pattern is given. A resolved multiplet fixes how
    many hydrogens stand ortho to it (its couplings of 6-10 Hz); a link through a coupling of 1-3.5 Hz puts its
    two ends meta, any other link ortho or meta. A heteroaromatic ring with the same hydrogens is not told apart.
    """
    from itertools import permutations

    copies = [i for i in members for _ in range(2 if system["counts"].get(i) == 2 else 1)]
    if len(copies) > 6 or any(system["counts"].get(i) in (3, 5) or not nodes[i]["couplings"] for i in members):
        return []   # an unresolved multiplet places no hydrogen: its integral alone names no ring
    ortho = {i: sum(count for j, count in nodes[i]["couplings"] if ORTHO_HZ[0] <= j <= ORTHO_HZ[1]) if nodes[i]["couplings"] else None
             for i in members}
    links = []
    for a, b, _ in system["links"]:
        if a in members and b in members:
            meta = any(META_HZ[0] <= j <= META_HZ[1] and abs(j - k) <= tolerance for j, _ in nodes[a]["couplings"] for k, _ in nodes[b]["couplings"])
            large = any(j > META_HZ[1] and abs(j - k) <= tolerance for j, _ in nodes[a]["couplings"] for k, _ in nodes[b]["couplings"])
            links.append((a, b, (2,) if meta and not large else (1,) if large else (1, 2)))
    found = []
    for pattern in RINGS:
        places = [place for place, letter in enumerate(pattern) if letter == "H"]
        if len(places) != len(copies):
            continue
        for order in set(permutations(copies)):
            at = {}
            for place, node in zip(places, order):
                at.setdefault(node, []).append(place)
            if all(ortho[node] is None or all(sum((place + step) % 6 in places for step in (1, -1)) == ortho[node] for place in spots)
                   for node, spots in at.items()) and all(
                    any(min((p - q) % 6, (q - p) % 6) in apart for p in at[a] for q in at[b]) for a, b, apart in links):
                found.append(pattern)
                break
    return found


def _chain(members, nodes, system):
    """(atoms, bonds) of a group of sp3, alkene and aldehyde hydrogens: one carbon per node (the two hydrogens of a CH2
    seen apart share theirs; 6 or 9 equal hydrogens are two or three methyl groups), a bond for each coupling. None
    when a hydrogen count is open or a carbon would hold more than four bonds."""
    atoms, bonds, carbon = [], [], {}
    twins = {i: nodes[i].get("twin") for i in members}
    for i in members:   # without a cross-peak: two alkene hydrogens coupled to one CH and to nothing else are its =CH2
        ends = [e for e in members if _kind(nodes[e]) == "alkene" and nodes[e]["c"] is None
                and [sorted(link[:2]) for link in system["links"] if e in link[:2]] == [sorted((i, e))]]
        if _kind(nodes[i]) == "alkene" and len(ends) == 2:
            twins[ends[0]], twins[ends[1]] = ends[1], ends[0]
    for i in members:
        twin, count = twins[i], system["counts"].get(i)
        if twin in carbon:
            carbon[i] = carbon[twin]
            atoms[carbon[i][0]]["h"] += nodes[i]["hydrogens"] != "CH2"
            atoms[carbon[i][0]]["nodes"].append(i)
            continue
        count = 2 if nodes[i]["hydrogens"] == "CH2" else count
        if count is None:
            return None
        carbon[i] = [len(atoms) + copy for copy in range(count // 3 if count in (6, 9) else 1)]
        atoms += [{"element": "C", "h": 3 if count in (6, 9) else count, "nodes": [i]} for _ in carbon[i]]
        if _kind(nodes[i]) == "aldehyde":
            atoms.append({"element": "O", "h": 0, "nodes": []})
            bonds.append([carbon[i][0], len(atoms) - 1, 2])
    for a, b, _ in system["links"]:
        if a in carbon and b in carbon and carbon[a] != carbon[b]:
            order = 2 if _kind(nodes[a]) == _kind(nodes[b]) == "alkene" else 1
            bonds += [[x, y, order] for x in carbon[a] for y in carbon[b] if [x, y, order] not in bonds]
    lone = [i for i in members if system["counts"].get(i) in (6, 9) and not any(i in link[:2] for link in system["links"])]
    for i in lone:   # equal methyl groups coupled to nothing sit on one carbon without hydrogen
        atoms.append({"element": "C", "h": 0, "nodes": []})
        bonds += [[x, len(atoms) - 1, 1] for x in carbon[i]]
    for index, atom in enumerate(atoms):
        atom["free"] = (4 if atom["element"] == "C" else 2) - atom["h"] - sum(order for a, b, order in bonds if index in (a, b))
        if atom["free"] < 0:
            return None
    return atoms, bonds


def _written(atoms, bonds, ring=False):
    """(SMILES with a * on every open valence, SMARTS of the atoms with their hydrogen counts) of a fragment."""
    from rdkit import Chem

    mol = Chem.RWMol()
    for atom in atoms:
        added = Chem.Atom(atom["element"])
        added.SetNoImplicit(True)
        added.SetNumExplicitHs(atom["h"])
        added.SetIsAromatic(ring)
        mol.AddAtom(added)
    for a, b, order in bonds:
        mol.AddBond(a, b, Chem.BondType.AROMATIC if ring else {1: Chem.BondType.SINGLE, 2: Chem.BondType.DOUBLE}[order])
    bare = mol.GetMol()
    smarts = Chem.MolToSmiles(bare, allHsExplicit=True)   # every atom in brackets with its hydrogens: valid as SMARTS
    for index, atom in enumerate(atoms):
        for _ in range(atom["free"]):
            mol.AddBond(index, mol.AddAtom(Chem.Atom(0)), Chem.BondType.SINGLE)
    return Chem.MolToSmiles(mol), smarts


def _next_to(node, count, bare):
    """What the open valence of an sp3 carbon points to, as far as its shifts say. The 1H shift is first brought to
    that of a methyl group (a CH2 lies about 0.3 ppm, a CH about 0.6 ppm lower in field than the methyl of the same
    neighbor)."""
    h, c = node["h"] - {3: 0., 2: .3, 1: .6}.get(count, 0.), node["c"]
    no_h = "a hydrogen-free " if bare else "a "
    if c is not None and c >= {3: 50., 2: 57., 1: 63.}.get(count, 57.) and h >= 2.9:
        return "on oxygen"
    if c is not None and {3: 33., 2: 38., 1: 45.}.get(count, 38.) <= c and h >= 2.4:
        return "on nitrogen"
    if h >= 2.9:
        return "on oxygen, nitrogen or a halogen" if c is None else "on a heteroatom or between two electron-poor groups"
    if h >= 1.7:
        return f"on {no_h}electron-poor carbon (C=O, C=N or aromatic)" + ("; nitrogen is not excluded without the carbon shift" if c is None else "")
    return f"on {no_h}sp3 carbon"


def _reach(carbon):
    return ("a ketone or aldehyde carbon" if carbon >= 185 else "a carboxyl-type carbon (ester, acid, amide)" if carbon >= 165
            else "an sp2 carbon" if carbon >= 100 else "a carbon on oxygen or nitrogen" if carbon >= 50 else "an sp3 carbon")


def _node_words(node, count):
    where = f"{node['h']:.2f}" + (f" / {node['c']:.1f}" if node["c"] is not None else "") + " ppm"
    said = [node["pattern"]] if node.get("pattern") else []
    if node["couplings"]:
        said[-1] += ", J = " + ", ".join(f"{j:.1f}" for j, _ in node["couplings"]) + " Hz"
    if node.get("sextet_inner"):
        said.append("four lines 1:2:2:1, the inner lines of a sextet")
    said.append(f"{count} H" if count else node["hydrogens"] or "hydrogens not counted")
    if node.get("overlapped"):
        said.append("under a multiplet shared with another carbon")
    if node.get("claimed"):
        said.append("also claimed by " + ", ".join(dict.fromkeys(node["claimed"])))
    return f"{where} ({'; '.join(said)})"


def fragments_of(nodes, systems, tolerance_hz=J_MATCH_HZ):
    """Named fragments with their open valences, from ``signals`` nodes and their ``spin_systems``.

    The aromatic hydrogens of a system are read as a benzene ring (``_ring``); its other hydrogens as a chain
    (``_chain``): alkyl groups, alkenes (cis below 11 Hz, trans above 14 Hz, open between) and aldehydes. A hydrogen
    coupled to nothing is a fragment only when it is an aldehyde or has a cross-peak or an HMBC correlation: a lone
    1H singlet names nothing. Each fragment: ``{"id", "name", "text", "smiles" (a * on each open valence), "smarts",
    "hydrogens", "unit" (area of one hydrogen), "signals", "evidence", "open", "reaches", "ties", "nodes"}``; ``open``
    says what each open valence points to as far as the data say, ``reaches`` the hydrogen-free carbons its hydrogens
    see in the HMBC, ``ties`` the other fragments they see. Where the data do not decide, the text says what is open.
    """
    found = []
    for system in systems:
        rings = [i for i in system["nodes"] if _kind(nodes[i]) == "aromatic"]
        rest = [i for i in system["nodes"] if i not in rings]
        inside = [(a, b) for a, b, _ in system["links"]]
        for members in [group for part in (rings, rest) for group in _components(len(nodes), [pair for pair in inside if pair[0] in part and pair[1] in part])
                        if group[0] in part]:
            lone = len(members) == 1
            node = nodes[members[0]]
            if lone and _kind(node) != "aldehyde" and not ((node["c"] is not None or node["hmbc"]) and _kind(node) != "aromatic"):
                continue
            counts = dict(system["counts"])
            if lone and node["hydrogens"] == "CH or CH3" and members[0] not in counts:   # a singlet where methyl groups lie is a methyl group
                counts[members[0]] = 3 if node["h"] <= 4.2 and node["c"] <= 62 else 1
            doubled = (members[0] in rings and not system["pinned"] and len(members) == 2 and all(counts.get(i) == 1 and nodes[i]["pattern"] == "d" for i in members))
            if lone and _kind(node) == "aldehyde":
                counts[members[0]] = 1
            fragment = {"nodes": members, "unit": system["unit"], "open": [], "evidence": [], "smiles": None, "smarts": None,
                        "hydrogens": sum(counts.get(i) or 0 for i in members) or None,
                        "signals": [signal for i in members for signal in nodes[i]["signals"]]}
            if members[0] in rings:
                patterns = _ring(members, nodes, dict(system, counts=counts), tolerance_hz)
                if doubled:   # two coupled ring signals of equal size: 2 H each (a para ring) as well as 1 H each
                    patterns = _ring(members, nodes, dict(system, counts={i: 2 for i in members}), tolerance_hz) + patterns
                fragment["name"] = (RINGS[patterns[0]] if len(patterns) == 1 else "two coupled aromatic doublets of equal size" if doubled
                                    else "aromatic hydrogens coupled to each other, ring pattern open")
                if len(patterns) == 1:
                    atoms = [{"element": "C", "h": int(letter == "H"), "free": int(letter == "X"), "nodes": []} for letter in patterns[0]]
                    fragment["smiles"], fragment["smarts"] = _written(atoms, [[place, (place + 1) % 6, 1] for place in range(6)], ring=True)
                    fragment["open"] = [f"{patterns[0].count('X')} ring position{'s' if patterns[0].count('X') > 1 else ''} without hydrogen"]
                if doubled:
                    fragment["open"].append("a para-disubstituted ring if each doublet is 2 H, two neighboring ring hydrogens if each is 1 H; "
                                            "nothing else here counts them")
                elif len(patterns) != 1:
                    fragment["hydrogens"] = None
                    fragment["open"].append("these couplings and integrals do not decide the ring pattern")
            else:
                # A count stands behind a name when the cross-peak fixes it (a CH2; a CH where no methyl group lies), or
                # when two or more resolved multiplets of the system have integrals in whole-number ratio. The area of
                # one hydrogen taken over from HMBC-tied systems is not enough: in a mixture a tie can be another compound's.
                resolved = [i for i in members if nodes[i].get("area") and not nodes[i].get("overlapped") and i in counts and nodes[i]["pattern"] != "m"]
                methyl = lone and node["hydrogens"] == "CH or CH3" and node["pattern"] == "s" and counts.get(members[0]) == 3
                sure = all(nodes[i]["hydrogens"] == "CH2" or _kind(nodes[i]) == "aldehyde" or len(_allowed(nodes[i])) == 1 or methyl
                           or i in resolved and len(resolved) > 1 for i in members)
                built = _chain(members, nodes, dict(system, counts=counts)) if sure else None
                if built is None:
                    fragment["hydrogens"] = None
                    fragment["name"] = ((f"C–H at {node['h']:.2f}" + (f" / {node['c']:.1f}" if node["c"] is not None else "") + " ppm, hydrogen count open")
                                        if lone else "coupled C–H groups, hydrogen counts open")
                    fragment["open"].append(
                        ("neither the cross-peak nor a coupled partner fixes its hydrogens, so no structure is drawn" + (
                            f"; {counts[members[0]]} H by its integral if it belongs with the fragments the HMBC ties it to"
                            if system["pinned"] and members[0] in counts else "")) if lone else
                        "no cross-peak sign or resolved multiplet fixes every hydrogen count (overlap), so no structure is drawn")
                else:
                    atoms, bonds = built
                    fragment["smiles"], fragment["smarts"] = _written(atoms, bonds)
                    plain = fragment["smiles"].replace("/", "").replace("\\", "")
                    fragment["name"] = CHAINS.get(plain) or "–".join(
                        ("CH3", "CH2", "CH", "C")[3 - atom["h"]] if atom["element"] == "C" else "O" for atom in atoms)
                    for a, b, how in system["links"]:
                        if a in members and b in members and _kind(nodes[a]) == _kind(nodes[b]) == "alkene" and nodes[a].get("twin") != b:
                            shared = [j for j, _ in nodes[a]["couplings"] if any(abs(j - k) <= tolerance_hz for k, _ in nodes[b]["couplings"])]
                            if shared and counts.get(a) == counts.get(b) == 1:
                                fragment["open"].append(f"J = {max(shared):.1f} Hz across the double bond: " + (
                                    "trans" if max(shared) > 14 else "cis" if max(shared) < 11 else "cis or trans"))
                    for atom in atoms:
                        if atom["free"] and atom["nodes"] and atom["element"] == "C":
                            i = atom["nodes"][0]
                            kind, bare = _kind(nodes[i]), bool(nodes[i]["couplings"] or nodes[i].get("pattern") == "s") and i not in system["open"]
                            odd = kind == "alkyl" and nodes[i]["h"] >= 5.5 and nodes[i]["c"] is not None
                            fragment["open"].append(
                                f"the carbon at {nodes[i]['h']:.2f} ppm is " + (
                                    f"no ordinary sp3 C–H (a hydrogen at {nodes[i]['h']:.2f} ppm on a carbon at {nodes[i]['c']:.1f} ppm): its nature is open" if odd
                                    else ("on a hydrogen-free atom" if bare else "on an atom not seen") if kind != "alkyl"
                                    else _next_to(nodes[i], atom["h"], bare))
                                + (f", {atom['free']} open valences" if atom["free"] > 1 else ""))
                    for i in members:
                        for j, missing in system["open"].get(i, []):
                            fragment["open"].append(f"the multiplet at {nodes[i]['h']:.2f} ppm has a coupling of {j:.1f} Hz to "
                                                    + (f"{missing} H" if missing else "hydrogens") + " not among these signals")
            fragment["evidence"] = [_node_words(nodes[i], counts.get(i)) for i in members] + [
                f"{how}: {nodes[a]['h']:.2f} – {nodes[b]['h']:.2f} ppm" for a, b, how in system["links"] if a in members and b in members]
            found.append(fragment)
    found.sort(key=lambda fragment: -(fragment["unit"] or 0.))
    owner = {i: fragment for fragment in found for i in fragment["nodes"]}
    for number, fragment in enumerate(found, 1):
        fragment["id"] = f"S{number}"
    aromatic = [node for node in nodes if _kind(node) == "aromatic" and node.get("area")]
    for fragment in found:
        fragment["reaches"], fragment["ties"] = [], []
        for i in fragment["nodes"]:
            for carbon in nodes[i]["hmbc"]:
                other = _carbon_owner(nodes, carbon)
                if other is None and any(node["c"] is not None and abs(node["c"] - carbon) <= SAME_CARBON_PPM for node in nodes):
                    fragment["evidence"].append(f"HMBC: {nodes[i]['h']:.2f} ppm to a carbon at {carbon:.1f} ppm, where more than one cross-peak lies")
                elif other is None:
                    fragment["reaches"].append({"h": nodes[i]["h"], "c": carbon, "kind": _reach(carbon)})
                    fragment["evidence"].append(f"HMBC: {nodes[i]['h']:.2f} ppm to {_reach(carbon)} at {carbon:.1f} ppm, which bears no hydrogen seen in the HSQC")
                elif other["id"] in owner and owner[other["id"]] is not fragment and owner[other["id"]]["id"] not in fragment["ties"]:
                    fragment["ties"].append(owner[other["id"]]["id"])
                    fragment["evidence"].append(f"HMBC: {nodes[i]['h']:.2f} ppm to the carbon at {other['c']:.1f} ppm of {owner[other['id']]['id']}")
        said = [fragment["name"][0].upper() + fragment["name"][1:] + ": " + "; ".join(fragment["evidence"][:len(fragment["nodes"])]) + "."]
        if fragment["open"]:
            said.append("Open: " + "; ".join(fragment["open"]) + ".")
        if fragment["reaches"]:
            said.append("Its hydrogens see " + ", ".join(sorted({f"{item['kind']} at {item['c']:.1f} ppm" for item in fragment["reaches"]})) + " (HMBC).")
        if fragment["ties"]:
            said.append("HMBC ties it to " + ", ".join(fragment["ties"]) + ".")
        if fragment["unit"] and fragment["nodes"][0] in owner and _kind(nodes[fragment["nodes"][0]]) != "aromatic" and not any(
                any(abs(node["area"] / fragment["unit"] - count) <= INTEGRAL_RATIO * count
                    for count in ((1, 2, 3, 5) if node["pattern"] == "m" else (1, 2))) for node in aromatic):
            said.append("No aromatic signal of its amount among the open signals: no aromatic ring with hydrogens belongs to it.")
        fragment["text"] = " ".join(said)
    return found


def read(multiplets, scans=(), residual=None, tolerance_hz=J_MATCH_HZ):
    """``signals``, ``spin_systems`` and ``fragments_of`` in one step, for multiplet rows and scans already limited to
    the open signals."""
    nodes = signals(multiplets, scans, residual)
    return fragments_of(nodes, spin_systems(nodes, scans, tolerance_hz), tolerance_hz)


LINE_SNR = 5.           # the tallest line of a multiplet that is read stands this many times above the spectrum's noise
                        # (the cut is whatever is just above the noise)
MOST_FRAGMENTS = 12     # fragments returned for one sample, the largest amounts first
_LINES = {}             # fitted lines of a 1H spectrum by their record's key, kept for the process


def line_fit(store, experiment):
    """``deconvolution.fit_lines`` of a saved 1H spectrum (the effective experiment), fitted once: the result is kept
    with the experiment as a record of kind "line-fit" and read again by every later call, in any process. None when
    the spectrum cannot be fitted. The fit of a 131,072-point spectrum takes 10 to 30 s."""
    import json
    from .deconvolution import METHOD, fit_lines
    from .models import input_hash, timestamp

    frequency = experiment["axes"][0].get("frequency_mhz")
    key = input_hash({"method": METHOD, "data": experiment["data_hash"], "axis": experiment["axes"][0]["values_hash"], "frequency": frequency})
    if key not in _LINES:
        saved = store.list("line-fit", input_hash=key)
        if saved:
            _LINES[key] = json.loads(store.read_artifact(saved[-1]["artifact_hash"]).decode("utf-8"))
        else:
            try:
                fit = fit_lines(store.read_array(experiment["axes"][0]["values_hash"]), store.read_array(experiment["data_hash"]), frequency)
            except (ValueError, RuntimeError):
                fit = None
            _LINES[key] = fit
            with store.transaction():
                digest = store.write_artifact(json.dumps(fit).encode("utf-8"), ".json")
                store.put("line-fit", {"id": "line-fit-" + key, "input_hash": key, "artifact_hash": digest,
                                       "experiment_id": experiment["id"], "created_at": timestamp()})
    return _LINES[key]


def multiplets_of(store, experiment):
    """(every multiplet of one 1H spectrum that is read, digital resolution in Hz): rows of ``multiplets.read``.

    Lines under ``LINE_SNR`` / 2 times the noise (``spectral_screen.noise_sd``) are not read, and a multiplet counts
    only with a line of ``LINE_SNR``. The integral is the area between the multiplet's outer lines (three line widths
    added) on the baseline of ``amounts.baseline``, as the amounts are measured; where another multiplet stands inside
    that window, the summed area of its fitted lines. On a spectrum whose app peaks the chemist cleared, only the
    multiplets that hold one of the chemist's picks (``screening_workflow.focus``)."""
    import numpy as np
    from . import amounts
    from .multiplets import read as read_lines
    from .screening_workflow import focus, holding_picks
    from .spectral_screen import noise_sd

    frequency = experiment["axes"][0].get("frequency_mhz")
    fit = line_fit(store, experiment) if frequency else None
    if fit is None:
        return [], 0.
    x, y = store.read_array(experiment["axes"][0]["values_hash"]), store.read_array(experiment["data_hash"])
    noise, step = noise_sd(y), float(np.median(np.abs(np.diff(x)))) * frequency
    width = fit["line_width_ppm"] * frequency
    rows = read_lines([line for line in fit["lines"] if line["height"] >= LINE_SNR / 2 * noise], frequency, max(.4, 2 * step), width)
    axis, flat, _ = amounts.baseline(x, y)
    reach = 3 * width / frequency
    for place, row in enumerate(rows):
        low, high = row["line_ppm"][0] - reach, row["line_ppm"][-1] + reach
        beside = [other for other in rows[max(0, place - 1):place + 2] if other is not row and other["category"] != "br"]
        inside = [other for other in beside if any(low <= ppm <= high for ppm in other["line_ppm"])]
        # a multiplet standing wholly inside the window is taken off it by its fitted area: a small narrow singlet (S/N 30)
        # 0.016 ppm from a triplet made the triplet's area its fitted lines' alone, 2.6 times smaller, and the starting
        # material of a crude lost its "areas agree"; one reaching past the window leaves the fitted area
        if row["category"] != "br" and all(low <= min(other["line_ppm"]) and max(other["line_ppm"]) <= high for other in inside):
            row["integral"] = max(amounts.integral(axis, flat, low, high) - sum(other.get("fitted_area") or 0. for other in inside), 0.)
    rows = [dict(row, experiment_id=experiment["id"]) for row in rows if row["height"] >= LINE_SNR * noise]
    picks = focus(store, experiment)
    return (rows if picks is None else holding_picks(rows, picks)), step


def _open_multiplets(store, experiment, closed, medium, claimed):
    """(rows of ``multiplets_of`` that no known compound accounts for, digital resolution in Hz) for one 1H spectrum.

    A multiplet is closed when a signal a known accounts for (``closed``: ppm and owner, from ``knowns.explained``)
    lies inside it; water closes only an unresolved line, since a resolved multiplet within its reach is not water.
    ``claimed`` (ppm and name: the 1H peaks the comparison gave to a compound it calls Found) is written on the row and
    closes nothing: a 1H match rests on a predicted shift alone."""
    from .knowns import MATCH_PPM

    rows, step = multiplets_of(store, experiment)
    found = []
    for row in rows:
        inside = [owner for ppm, owner in closed if row["range_ppm"][0] - .002 <= ppm <= row["range_ppm"][1] + .002]
        if any(owner != "water" or row["category"] in ("s", "m", "br") for owner in inside) or any(
                row["range_ppm"][0] - MATCH_PPM["1H"] <= ppm <= row["range_ppm"][1] + MATCH_PPM["1H"] for ppm, _ in medium):
            continue
        found.append(dict(row, claimed=sorted({name for ppm, name in claimed if row["range_ppm"][0] - .002 <= ppm <= row["range_ppm"][1] + .002})))
    return found, step


PIECES = "signals not read as fragments"


def open_fragments(store, sample_id=None, screen=None) -> list:
    """The fragments the open signals of one sample form, largest amount first, with no model call: the Analyze
    chain's entry point (records of kind "signal-fragment").

    Read: the sample's saved comparison (its picked cross-peaks), its 1H spectrum (``_open_multiplets``), what known
    compounds account for (``knowns.explained``: the standard, solvents, residues, satellites, map artifacts, which
    are taken out) and what the comparison assigned to compounds it calls Found (kept, and named on the signal). A
    fragment is left out when a Found compound claims half or more of its signals (the butyl chain of a salt whose
    other half the comparison found is not an open fragment), and a multiplet on a line of the tube's medium
    (``knowns.medium``) is closed. Each fragment is ``fragments_of``'s, with
    ``per_standard`` (mol per mol of the internal standard, from the area of one hydrogen against the standard's in
    the measured amounts; None without a standard), ``relative`` (``{"amount", "to", "by"}`` when the amounts are
    relative to another compound) and ``method``. At most ``MOST_FRAGMENTS``; ``more`` on the last one says how many
    were cut. ``screen``: the sample's comparison when the caller holds it (looking it up costs seconds on a large
    experiment).

    Pieces are not listed: a group of coupled C-H whose hydrogen counts stay open, and a lone C-H that no HMBC
    correlation places, are counted in one last entry named ``PIECES`` ("id" "S0"), which says the open signals there
    are too crowded to read. Rings, and a lone C-H the HMBC ties to another fragment, are kept as observed.
    """
    from . import assignments, knowns, result_text, tubes
    from .processed_spectra import effective_experiment
    from .processing import RESIDUAL_1H, RESIDUAL_13C, normalize_solvent
    from .screening_workflow import saved_screen

    own = (store.list("analysis") or [{}])[-1].get("sample_id")
    sample_id = sample_id or own
    screen = screen or saved_screen(store, sample_id)
    if not screen:
        return []
    experiments = {record["id"]: record for record in store.list("experiment")
                   if record.get("role") == "target" and record.get("sample_id", own) == sample_id}
    closed = {}
    for item in knowns.explained(store, sample_id):
        closed.setdefault(item["experiment_id"], []).append((item["peak_id"], item["position"], item["owner"]))
    medium = [(line[0], entry["name"]) for entry in knowns.medium(store, sample_id) for line in entry["lines"]["1H"]]
    names = {candidate["id"]: candidate.get("name") or candidate.get("smiles") or "a listed compound" for candidate in store.list("candidate")}
    states = {row["candidate_id"]: result_text.result(row, None, screen.get("fragments"))[0] for row in screen.get("results", [])}
    claimed = {}
    for item in assignments.from_screen(store, screen):
        if states.get(item["candidate_id"]) == "found":
            claimed.setdefault(item["experiment_id"], []).append((item["peak"], names[item["candidate_id"]]))
    scans, solvent = [], None
    for scan in screen.get("scans", []):
        experiment = experiments.get(scan.get("experiment_id"))
        if experiment is None or scan.get("dimension") != 2:
            continue
        solvent = solvent or normalize_solvent(experiment.get("solvent") or experiment.get("metadata", {}).get("solvent"))
        gone = {peak_id for peak_id, _, _ in closed.get(experiment["id"], [])}
        theirs = claimed.get(experiment["id"], [])
        scans.append(dict(scan, peaks=[dict(peak, claimed=sorted({name for place, name in theirs if place.get("ppm2") is not None
                                                                   and abs(place["ppm"] - peak["positions"][0]) <= .005
                                                                   and abs(place["ppm2"] - peak["positions"][1]) <= .05}))
                                       for peak in scan["peaks"] if peak["id"] not in gone]))
    residual = (RESIDUAL_1H[solvent], RESIDUAL_13C[solvent]) if solvent in RESIDUAL_13C and solvent in RESIDUAL_1H else None
    protons = [effective_experiment(store, record) for record in experiments.values() if record["dimension"] == 1 and record["isotopes"] == ["1H"]]
    try:
        amounts_record = tubes.current(store, screen if sample_id == own else None) or {}
    except Exception:   # amounts are a help here, never a reason for the fragments to fail
        amounts_record = {}
    found = []
    for place, proton in enumerate(protons or [None]):
        rows, step = [], 0.
        if proton is not None:
            ids = {proton["id"], proton.get("source_experiment_id")}
            rows, step = _open_multiplets(
                store, proton, [(position[0], owner) for eid in ids for _, position, owner in closed.get(eid, [])], medium,
                [(peak["ppm"], name) for eid in ids for peak, name in claimed.get(eid, []) if peak.get("ppm2") is None])
        nodes = signals(rows, scans if place == 0 else [], residual)
        tolerance = max(J_MATCH_HZ, 2 * step)
        tube = next((tube for tube in amounts_record.get("tubes", []) if proton is not None and tube.get("measured")
                     and tube.get("experiment_id") in ids), None)
        for fragment in fragments_of(nodes, spin_systems(nodes, scans if place == 0 else [], tolerance), tolerance):
            if 2 * sum(bool(nodes[i]["claimed"]) for i in fragment["nodes"]) >= len(fragment["nodes"]):
                continue
            if place:   # a further 1H spectrum of the sample: its fragments are numbered apart
                fragment["id"] = f"S{place + 1}.{fragment['id'][1:]}"
            fragment.update(per_standard=None, relative=None, method=OPEN_METHOD, sample_id=sample_id,
                            claimed=sorted({name for i in fragment["nodes"] for name in nodes[i]["claimed"]}))
            if tube and fragment["unit"] and tube["measured"].get("unit_area"):
                amount, reference = fragment["unit"] / tube["measured"]["unit_area"], tube.get("reference") or {}
                if reference.get("by") in ("chosen", "internal standard"):
                    fragment["per_standard"] = amount
                    fragment["text"] += f" Amount: {amount:.2g} per standard, from the integral of one hydrogen."
                else:
                    fragment["relative"] = {"amount": amount, "to": names.get(reference.get("id")), "by": reference.get("by")}
                    fragment["text"] += (f" Amount: {amount:.2g} relative to {names.get(reference.get('id')) or 'the reference compound'} "
                                         f"({reference.get('by')}); the tube has no internal standard.")
            found.append(fragment)
    found.sort(key=lambda fragment: -(fragment["unit"] or 0.))
    whole = [fragment for fragment in found if "ring" in fragment["name"] or "phenyl" in fragment["name"] or "aromatic" in fragment["name"]
             or fragment["ties"] or fragment["smiles"] is not None and (len(fragment["nodes"]) > 1 or fragment["reaches"]
                                                                        or fragment["name"] in ("aldehyde", "methyl"))]
    pieces = [fragment for fragment in found if not any(fragment is kept for kept in whole)]
    if len(whole) > MOST_FRAGMENTS:
        whole, cut = whole[:MOST_FRAGMENTS], len(whole) - MOST_FRAGMENTS
        whole[-1]["more"] = cut
    if pieces:
        count = len(pieces)
        whole.append({"id": "S0", "name": PIECES, "smiles": None, "smarts": None, "per_standard": None, "relative": None, "unit": None,
                      "hydrogens": None, "method": OPEN_METHOD, "sample_id": sample_id, "nodes": [], "evidence": [], "open": [],
                      "reaches": [], "ties": [], "claimed": [], "signals": [signal for fragment in pieces for signal in fragment["signals"]],
                      "text": (f"{count} further group{'s' if count != 1 else ''} of open signals {'are' if count != 1 else 'is'} not read as "
                               f"{'fragments' if count != 1 else 'a fragment'}: the multiplets there overlap or stand alone, so neither "
                               "couplings, cross-peak signs nor whole-number integrals place them.")})
    return whole
