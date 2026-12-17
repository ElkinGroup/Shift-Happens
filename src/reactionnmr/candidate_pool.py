"""A wide pool of structures a reaction could hold, for the spectra to choose from.

The checklist (`reaction_candidates.reaction_checklist`) is short because every entry is predicted and ranked.
The pool is the opposite: hundreds to thousands of structures made mechanically, with no judgement about which
is likely, to be cut afterwards by LC-MS formula and by which detected signals each one explains. Two dataset-free
mechanical generators, neither a model:

- `rule_rounds`: every reaction rule of the checklist, applied with element and reagent-class conservation, to each drawn
  species and to each pair, then to what that made, for a number of rounds. A drawn metal complex is listed by the
  checklist and reacts in no generator (`reaction_candidates.reacting_reagents`).
- `group_exchange`: each drawn species with one small group removed, replaced or added. The groups are a fixed
  table of small groups the elements of the flask can supply, and the small groups the drawn species carry.

Candidates come back in the order they are kept when the pool is cut to a size: fewer steps from a drawn species
first. Nothing here is evidence that a structure is present.

`propose` then chooses from the pool for what the listed compounds leave unexplained: with an observed mass that no
listed compound explains, the pool structures of that mass, best NMR match first; without one, the structures the
found / not-found rule accepts when the whole pool is judged beside the list, each with the look-alikes it cannot be
told from. `compositions` writes a mass that no structure explains as a sum of the flask's units, and proposes no
structure.
"""
from __future__ import annotations

from .reaction_candidates import (ANHYDRIDE, AROMATIZATION, BOND_FORMING, DIAZONIUM_FATES, FLASK_STEPS, HALOGENATIONS,
                                  REAGENT_ACTIONS, REAGENT_FATES, SIDE_REACTIONS, SMALLEST_FRAGMENT, WIDER_REACTIONS, _apply,
                                  _rule, aromatized, intramolecular_cyclizations, named_conditions, prototropic_tautomers,
                                  reacting_reagents, ring_openings)

ROUNDS = 2
WIDEST_ROUND = 300    # structures of one round taken into the next; bounds the cost of a round
MOST = 10000          # structures one generator makes for one scheme
LARGEST_GROUP = 11    # heavy atoms of a group moved between species (covers Boc 7, Bn 7, Bz 8, Tf 8, Cbz 10, Ts 11)

# Small groups, with the elements besides carbon, hydrogen and oxygen that the flask must hold to supply them.
# Oxygen is taken as always there (water, air, workup). Each is written with its attachment point as [1*].
FIXED_GROUPS = [
    ("hydrogen", "[1*][H]", ()), ("hydroxyl", "[1*]O", ()),
    ("amino", "[1*]N", ("N",)), ("cyano", "[1*]C#N", ("N",)), ("nitroso", "[1*]N=O", ("N",)), ("nitro", "[1*][N+](=O)[O-]", ("N",)),
    ("diazonium", "[1*][N+]#N", ("N",)), ("azido", "[1*]N=[N+]=[N-]", ("N",)),
    ("fluoro", "[1*]F", ("F",)), ("chloro", "[1*]Cl", ("Cl",)), ("bromo", "[1*]Br", ("Br",)), ("iodo", "[1*]I", ("I",)),
    ("thiol", "[1*]S", ("S",)),
]
_ON_HETEROATOM = {"hydrogen", "nitroso"}   # the fixed groups that also go on N or O (N-nitroso, nitrite ester)
_CARRIED_BY = {"C", "Si", "S", "P", "B"}   # a moved group goes onto N or O only through one of these atoms


def _species(reaction: dict, keys=("products", "reactants", "reagents")) -> list:
    """The carbon-holding pieces of the drawn species, as drawn and without their charges, large enough to matter.
    Of the reagents, those the rules react (`reaction_candidates.reacting_reagents`): no metal complex, and the
    alcohols and ketones the work-up names."""
    from rdkit import Chem
    from rdkit.Chem.MolStandardize import rdMolStandardize

    found = {}
    for key in keys:
        for smiles in reacting_reagents(reaction) if key == "reagents" else reaction.get(key, []):
            whole = Chem.MolFromSmiles(smiles)
            for part in Chem.GetMolFrags(whole, asMols=True) if whole is not None else ():
                if not any(atom.GetAtomicNum() == 6 for atom in part.GetAtoms()):
                    continue
                for form in (part, rdMolStandardize.Uncharger().uncharge(Chem.Mol(part))):
                    found.setdefault(Chem.MolToSmiles(form), form)
    return list(found.values())


def rule_rounds(reaction: dict, rounds: int = ROUNDS, widest: int = WIDEST_ROUND, most: int = MOST) -> list[dict]:
    """Every rule on every drawn species and pair, then on the first ``widest`` structures that made, ``rounds`` times.

    Stops at ``most`` structures: a large molecule with many reacting sites gives hundreds of products per parent.
    """
    from rdkit import Chem

    drawn = _species(reaction)
    max_drawn_ha = max((part.GetNumHeavyAtoms() for part in drawn), default=0)
    step_widest = min(widest, 40) if max_drawn_ha > 75 else widest
    drawn_tauts = [t for part in drawn for t in prototropic_tautomers(part, limit=3)]
    named = named_conditions(reaction)
    held = {atom.GetSymbol() for key in ("reactants", "reagents", "products")
            for smiles in (reacting_reagents(reaction) if key == "reagents" else reaction.get(key, []))
            for atom in (Chem.MolFromSmiles(smiles) or Chem.Mol()).GetAtoms()}
    nox_query = Chem.MolFromSmarts("[$([NX2]=O),$([NX3+](=O)[O-]),$(N#[O+]),$([N+]#N)]")
    has_nox = bool(named.get("nitrosating") or named.get("nitrating")) or any(
        part.HasSubstructMatch(nox_query) for part in drawn)

    def _allowed_in_pool(needs: tuple[str, ...]) -> bool:
        if any(c in needs for c in ("nitrosating", "nitrating")) and not has_nox:
            return False
        if any(c in needs for c in ("fluoride", "fluoride donor", "deoxyfluorinating")):
            if "F" not in held and not any(named.get(c) for c in ("fluoride", "fluoride donor", "deoxyfluorinating")):
                return False
        if any(c in needs for c in ("chloride", "chlorinated solvent", "deoxychlorinating")):
            if "Cl" not in held and not any(named.get(c) for c in ("chloride", "chlorinated solvent", "deoxychlorinating")):
                return False
        if any(c in needs for c in ("bromide", "deoxybrominating")):
            if "Br" not in held and not any(named.get(c) for c in ("bromide", "deoxybrominating")):
                return False
        if "iodide" in needs and "I" not in held and not named.get("iodide"):
            return False
        for req in ("DMF or DMA", "tert-butyl source", "aryl phosphine", "azide"):
            if req in needs and not named.get(req):
                return False
        return True

    halogens = held & {"Cl", "Br", "I"}
    hal_atoms = [{"Cl": 17, "Br": 35, "I": 53}[h] for h in sorted(halogens)]
    flask = [(name, smarts) for name, needs, smarts, *_ in FLASK_STEPS if _allowed_in_pool(needs)]
    one = ([(name, smarts) for name, smarts, *_ in SIDE_REACTIONS + WIDER_REACTIONS + REAGENT_FATES]
           + [(name, smarts) for name, needs, smarts, _ in REAGENT_ACTIONS + DIAZONIUM_FATES if _allowed_in_pool(needs)]
           + [(name, smarts.replace("[X]", halogen)) for name, smarts in HALOGENATIONS for halogen in sorted(halogens)]
           + [rule for rule in flask if _rule(rule[1]).GetNumReactantTemplates() == 1])
    two = BOND_FORMING + [ANHYDRIDE[:2]] + [rule for rule in flask if _rule(rule[1]).GetNumReactantTemplates() == 2]
    seen = {Chem.MolToSmiles(part) for part in drawn}
    found, frontier = [], [(part, "a drawn species") for part in drawn]
    for step in range(1, rounds + 1):
        made = []

        def keep(smiles, name, parent):
            if smiles not in seen:
                seen.add(smiles)
                made.append({"smiles": smiles, "source": "rules", "steps": step,
                             "reason": f"{name}, {'on' if step == 1 else 'then on'} {parent}."})

        partners = drawn_tauts if step == 1 else drawn
        for part, origin in frontier:
            if len(found) + len(made) >= most:
                break
            label = origin if step == 1 else f"the product of: {origin}"
            for name, smarts in one:
                for smiles in _apply(smarts, [part]):
                    keep(smiles, name, label)
            for smiles, _ in aromatized(part):
                keep(smiles, AROMATIZATION[0], label)
            for item in intramolecular_cyclizations(part):
                keep(item["smiles"], item["name"], label)
            for item in ring_openings(part, nucleophiles=partners, water=True, halides=hal_atoms):
                keep(item["smiles"], item["name"], label)
            part_forms = prototropic_tautomers(part, limit=3) if step == 1 else [part]
            for pf in part_forms:
                for other in partners + ([pf] if step > 1 else []):
                    if step > 1 and pf.GetNumHeavyAtoms() + other.GetNumHeavyAtoms() > 160:
                        continue
                    for name, smarts in two:
                        for pair in ((pf, other), (other, pf)):
                            for smiles in _apply(smarts, pair):
                                keep(smiles, name, label)
        found += made
        frontier = [(Chem.MolFromSmiles(entry["smiles"]), entry["reason"].rstrip(".")) for entry in made[:step_widest]]
    return found


def _zip(core, group) -> str | None:
    """Canonical SMILES of a core and a group joined at their attachment points; None when that is not a molecule."""
    from rdkit import Chem

    try:
        params = Chem.MolzipParams()
        params.label = Chem.MolzipLabel.Isotope
        joined = Chem.RemoveHs(Chem.molzip(core, group, params))
        Chem.SanitizeMol(joined)
    except Exception:   # valence or aromaticity does not allow this group here
        return None
    return Chem.MolToSmiles(joined) if joined.GetNumHeavyAtoms() >= SMALLEST_FRAGMENT else None


def _cuts(molecule):
    """Each acyclic single bond that separates a small group from the rest: (core, group, core atom, group atom)."""
    from rdkit import Chem

    for bond in molecule.GetBonds():
        if bond.IsInRing() or bond.GetBondType() != Chem.BondType.SINGLE:
            continue
        try:
            pieces = Chem.GetMolFrags(Chem.FragmentOnBonds(molecule, [bond.GetIdx()], dummyLabels=[(1, 1)]), asMols=True)
        except Exception:
            continue
        if len(pieces) != 2:
            continue
        core, group = sorted(pieces, key=lambda piece: -piece.GetNumHeavyAtoms())
        if group.GetNumHeavyAtoms() - 1 > LARGEST_GROUP or core.GetNumHeavyAtoms() - 1 < group.GetNumHeavyAtoms() - 1:
            continue
        ends = {piece: next(atom.GetNeighbors()[0].GetSymbol() for atom in piece.GetAtoms() if atom.GetAtomicNum() == 0)
                for piece in (core, group)}
        yield core, group, ends[core], ends[group]


def _aromatic_ch(molecule):
    """The molecule with an attachment point on one aromatic C-H of each kind."""
    from rdkit import Chem

    ranks = list(Chem.CanonicalRankAtoms(molecule, breakTies=False))
    done = set()
    for atom in molecule.GetAtoms():
        if atom.GetIsAromatic() and atom.GetAtomicNum() == 6 and atom.GetTotalNumHs() and ranks[atom.GetIdx()] not in done:
            done.add(ranks[atom.GetIdx()])
            core = Chem.RWMol(molecule)
            point = core.AddAtom(Chem.Atom(0))
            core.GetAtomWithIdx(point).SetIsotope(1)
            core.AddBond(atom.GetIdx(), point, Chem.BondType.SINGLE)
            try:
                Chem.SanitizeMol(core)
            except Exception:
                continue
            yield core.GetMol()


def _hetero_h(molecule):
    """The molecule with an attachment point in place of one hydrogen on each kind of N-H or O-H."""
    from rdkit import Chem

    ranks = list(Chem.CanonicalRankAtoms(molecule, breakTies=False))
    done = set()
    for atom in molecule.GetAtoms():
        if atom.GetSymbol() in ("N", "O") and atom.GetTotalNumHs() and not atom.GetFormalCharge() and ranks[atom.GetIdx()] not in done:
            done.add(ranks[atom.GetIdx()])
            core = Chem.RWMol(molecule)
            if atom.GetNumExplicitHs():
                core.GetAtomWithIdx(atom.GetIdx()).SetNumExplicitHs(atom.GetNumExplicitHs() - 1)
            point = core.AddAtom(Chem.Atom(0))
            core.GetAtomWithIdx(point).SetIsotope(1)
            core.AddBond(atom.GetIdx(), point, Chem.BondType.SINGLE)
            try:
                Chem.SanitizeMol(core)
            except Exception:
                continue
            yield core.GetMol()


def group_exchange(reaction: dict, elements_from=("reactants", "reagents", "products")) -> list[dict]:
    """Each drawn species with one small group removed, replaced by another, or added to a ring C-H, N-H or O-H.

    Groups: `FIXED_GROUPS` whose elements the species named by ``elements_from`` hold, and every group of at most
    `LARGEST_GROUP` heavy atoms that a drawn species carries on an acyclic single bond. Order: losses, swaps at a
    carbon, groups moved onto N or O, groups added to a ring C-H.
    """
    from rdkit import Chem

    drawn = _species(reaction)
    seen = {Chem.MolToSmiles(part) for part in drawn}
    held = {atom.GetSymbol() for key in elements_from
            for smiles in (reacting_reagents(reaction) if key == "reagents" else reaction.get(key, []))   # a catalyst's fluorine is not on offer
            for atom in (Chem.MolFromSmiles(smiles) or Chem.Mol()).GetAtoms()}
    fixed = [(name, Chem.MolFromSmiles(smiles, sanitize=False)) for name, smiles, needs in FIXED_GROUPS
             if all(element in held for element in needs)]
    on_hetero_atom = [entry for entry in fixed if entry[0] in _ON_HETEROATOM and entry[0] != "hydrogen"]
    carried = {}   # group SMILES -> (molecule, the atom it attaches through)
    for part in drawn:
        for _, group, _, end in _cuts(part):
            carried.setdefault(Chem.MolToSmiles(group), (group, end))
    tiers = [[], [], [], [], []]   # loss, fixed group at a carbon, moved group on N or O, moved group at a carbon, on a ring C-H

    def keep(tier, smiles, what):
        if smiles is not None and smiles not in seen:
            seen.add(smiles)
            tiers[tier].append({"smiles": smiles, "source": "group exchange", "steps": 1, "reason": what})

    hydrogen = Chem.MolFromSmiles("[1*][H]", sanitize=False)
    for part in drawn:
        if part.GetNumHeavyAtoms() < SMALLEST_FRAGMENT:
            continue
        name = Chem.MolToSmiles(part)
        for core, group, core_end, group_end in _cuts(part):
            leaving = Chem.MolToSmiles(group).replace("[1*]", "-")
            on_carbon = core_end == "C" and group_end != "C"
            on_hetero = core_end in ("N", "O", "S") and group_end in _CARRIED_BY
            if not (on_carbon or on_hetero):
                continue
            keep(0, _zip(core, hydrogen), f"{name} without its {leaving} group.")
            for label, other in fixed if on_carbon else on_hetero_atom:
                keep(1, _zip(core, other), f"{name} with {label} in place of {leaving}.")
            for text, (other, end) in carried.items():
                if on_carbon or end in _CARRIED_BY:
                    keep(3 if on_carbon else 2, _zip(core, other), f"{name} with {text.replace('[1*]', '-')} in place of {leaving}.")
        for core in _hetero_h(part):
            for label, other in on_hetero_atom:
                keep(1, _zip(core, other), f"{name} with {label} on an N-H or O-H.")
            for text, (other, end) in carried.items():
                if end in _CARRIED_BY:
                    keep(2, _zip(core, other), f"{name} with {text.replace('[1*]', '-')} on an N-H or O-H.")
        for core in _aromatic_ch(part):
            for label, other in fixed:
                if label != "hydrogen":
                    keep(4, _zip(core, other), f"{name} with {label} on a ring C-H.")
            for text, (other, _) in carried.items():
                keep(4, _zip(core, other), f"{name} with {text.replace('[1*]', '-')} on a ring C-H.")
    return [entry for tier in tiers for entry in tier]


def checklist_entries(reaction: dict) -> list[dict]:
    """The checklist's own structures beyond the drawn species, ticked ones first."""
    from .reaction_candidates import reaction_checklist

    listed = [item for item in reaction_checklist(reaction)["candidates"]
              if item["role"] not in ("Starting material", "Intended product", "Unreacted reagent", "Reaction solvent")]
    return [{"smiles": item["smiles"], "source": "checklist", "steps": 1, "reason": item["reason"],
             **{key: item[key] for key in ("form_of", "preformed_ion") if key in item}}
            for item in sorted(listed, key=lambda item: not item["suggested"])]


def merge(listed: list[dict], rules: list[dict], swaps: list[dict], others: list[dict], limit: int = MOST) -> list[dict]:
    """One pool from the checklist and the generators: one-step structures first, cut to ``limit``.

    ``others`` are the entries of the later generators in the order they are to stand (activated nitrogen, the
    written reagent rules, then the reagent table); their one-step entries follow group exchange.
    """
    seen, merged = set(), []
    one_step = [entry for entry in rules if entry["steps"] == 1] + swaps + [entry for entry in others if entry["steps"] == 1]
    for entry in listed + one_step + [entry for entry in rules + others if entry["steps"] > 1]:
        if entry["smiles"] not in seen:
            seen.add(entry["smiles"])
            merged.append(entry)
    return merged[:limit]


def pool(reaction: dict, limit: int = MOST, rounds: int = ROUNDS) -> list[dict]:
    """The textbook checklist, then the two dataset-free generators (rule_rounds and group_exchange), cut to ``limit``."""
    return merge(checklist_entries(reaction), rule_rounds(reaction, rounds), group_exchange(reaction), [], limit)


# ---- a mass as a sum of the flask's units -------------------------------------------------------------

MOST_UNITS = 4          # molecules joined in one composition
MOST_OF_ONE = 3         # copies of one unit
_ARYL_LEAVING = "[c:1][$(C#N),Cl,Br,I,$([BX3]),$([N+]#N),$(OS(=O)(=O)C(F)(F)F)]>>[c:1]"   # what a coupling replaces on a ring


def flask(store, found=(), named: bool = False) -> dict:
    """The reaction record as `compositions` and `explain` take it, with ``found``: the SMILES of the listed compounds
    the comparison found (they are units too; the internal standard is not, it is in the tube to be counted and a
    mass is not built from it). ``named``: the chemist's names of the listed compounds go with it (``names``, by
    canonical SMILES), so a composition reads "two units of the alcohol" on this computer's screen; a question that
    leaves this computer is built without them."""
    from rdkit import Chem
    from .knowns import _canonical, tube_knowns
    from .result_text import AUTO_NAME

    standards = set(tube_knowns(store)["standards"]) | {_canonical(item.get("smiles")) for item in store.list("candidate")
                                                         if item.get("background")}   # the tube's background is no precursor
    made = dict((store.list("reaction") or [{}])[-1], found=[smiles for smiles in found if smiles and _canonical(smiles) not in standards])
    if named:
        made["names"] = {}
        for item in store.list("candidate"):
            mol = Chem.MolFromSmiles(item.get("smiles") or "")
            name = (item.get("name") or "").strip()
            if mol is not None and name and not AUTO_NAME.fullmatch(name):
                made["names"].setdefault(Chem.MolToSmiles(mol), name)
    return made


def in_words(composition: dict) -> str:
    """A composition as a chemist says it: "two units of the alcohol less 2 H", "styrene and dimethylacetamide and an
    oxygen more"."""
    count = {1: "", 2: "two units of ", 3: "three units of "}
    said = " and ".join(count.get(part["count"], f"{part['count']} units of ") + part["name"] for part in composition["parts"])
    changes = composition["changes"]
    return (said + (" and an oxygen more" if changes["O"] else "") + (" and a CH2 more" if changes["CH2"] else "")
            + (f" less {-changes['H']} H" if changes["H"] < 0 else " and 2 H more" if changes["H"] else ""))


def _units(flask: dict) -> list[tuple]:
    """(name, element counts, exact mass, SMILES, SMILES of the compound it is the arene of or None) of what the flask
    can build a product from: each reactant, reagent and solvent as a neutral molecule, the products the scheme draws
    and the listed compounds the comparison found (``flask["found"]``, SMILES, when the caller knows them: a product
    reacts on, with itself or with what is left of the starting material), and the arene left when a coupling takes
    a ring's leaving group (cyano, halide, boron, diazonium, triflate), named "aryl of ..."."""
    from rdkit import Chem
    from .common_impurities import name_of
    from .ions import _molecule
    from .reaction_candidates import _organic_parts, table_name

    found, names = {}, flask.get("names") or {}
    for smiles in [*flask.get("reactants", []), *reacting_reagents(flask), *flask.get("products", []), *flask.get("found", [])]:
        for part in _organic_parts(smiles):
            whole = Chem.MolToSmiles(part)
            name = names.get(whole) or name_of(whole) or table_name(whole) or _formula(_molecule(whole)[2])
            found.setdefault(whole, (name, None))
            for arene in _apply(_ARYL_LEAVING, [part]):
                found.setdefault(arene, (name_of(arene) or table_name(arene) or f"aryl of {name} (as its arene)", whole))
    return [(name, _molecule(smiles)[2], _molecule(smiles)[1], smiles, parent) for smiles, (name, parent) in found.items()]


def _formula(composition) -> str:
    """Element counts as a formula in Hill order."""
    first = [element for element in ("C", "H") if composition.get(element)] if composition.get("C") else []
    return "".join(f"{element}{composition[element] if composition[element] > 1 else ''}"
                   for element in first + sorted(element for element in composition if composition[element] > 0 and element not in first))


def compositions(mass: float, flask: dict, tolerance: float = .3, most: int = 5) -> list[dict]:
    """A neutral mass that no candidate explains, written as a sum of the flask's units; it proposes no structure.

    Tested: mass = sum of n units - k x 2 H (+ O) (+ CH2), with at most `MOST_UNITS` units in all, at most
    `MOST_OF_ONE` of one kind, k from none to one per unit (each new bond between two units can cost two hydrogens;
    one more allows a double bond or ring), and at most one O and one CH2. Where the flask reduces (a hydride, or
    radical conditions: `mechanism._RADICAL`), + 2 H is tested too, in place of the loss: two ketones joined at their
    carbonyl carbons are a pinacol, two units and two hydrogens more. ``flask`` is the reaction record;
    ``tolerance`` the instrument's mass tolerance in Da. Returns the ``most`` simplest that fit, fewest units first, then
    fewest changes, then smallest error: ``{"text", "formula", "mass", "error_da", "units", "parts", "changes"}``, with
    text such as "N,N-dimethylacetamide + styrene + benzonitrile − 2 H". ``parts`` names the units for `explain`:
    ``[{"name", "smiles", "count", "of"}]``, ``of`` being the drawn compound when the unit is the arene of one;
    ``changes`` is ``{"H": -2 k or 2, "O": 0 or 1, "CH2": 0 or 1}``. A single unit unchanged is left out: it is a listed
    compound. At unit resolution several compositions fit most masses by chance, so one is a lead for the chemist
    and no evidence.
    """
    from collections import Counter
    from itertools import combinations_with_replacement, product
    from .ions import MASS
    from .mechanism import _RADICAL
    from .reaction_candidates import named_conditions

    units = _units(flask)
    named = named_conditions(flask)
    reduces = any(named[condition] for condition in (*_RADICAL, "hydride"))
    found = []
    for size in range(1, MOST_UNITS + 1):
        for chosen in combinations_with_replacement(range(len(units)), size):
            counts = Counter(chosen)
            if max(counts.values()) > MOST_OF_ONE:
                continue
            base = sum(units[index][2] for index in chosen)
            for pairs, oxygen, methylene in product(range(-1 if reduces else 0, size + 1), (0, 1), (0, 1)):   # -1: two hydrogens more
                if size == 1 and not (pairs or oxygen or methylene):
                    continue
                total = base - 2 * pairs * MASS["H"] + oxygen * MASS["O"] + methylene * (MASS["C"] + 2 * MASS["H"])
                if abs(total - mass) > tolerance:
                    continue
                made = Counter()
                for index in chosen:
                    made.update(units[index][1])
                made.update({"H": 2 * methylene - 2 * pairs, "C": methylene, "O": oxygen})
                if any(count < 0 for count in made.values()):
                    continue
                text = " + ".join((f"{count} " if count > 1 else "") + units[index][0] for index, count in counts.items())
                text += ((" + O" if oxygen else "") + (" + CH2" if methylene else "")
                         + (f" − {2 * pairs} H" if pairs > 0 else " + 2 H" if pairs else ""))
                found.append({"text": text, "formula": _formula(made), "mass": round(total, 4), "error_da": round(mass - total, 4),
                              "units": size, "changes": {"H": -2 * pairs, "O": oxygen, "CH2": methylene},
                              "parts": [{"name": units[index][0], "smiles": units[index][3], "count": count, "of": units[index][4]}
                                        for index, count in counts.items()]})
    found.sort(key=lambda item: (item["units"], abs(item["changes"]["H"]) // 2 + item["changes"]["O"] + item["changes"]["CH2"], abs(item["error_da"])))
    return found[:most]


def explain(composition: dict, flask: dict, fragments=()) -> list[dict]:
    """Structures of one composition's formula that its units reach by elementary steps, each with the steps written
    out (`mechanism.search`, whose record also says when a limit ended the search early).

    ``composition`` is an entry of `compositions`, ``flask`` the reaction record, ``fragments`` substructures the
    spectra show (SMARTS, SMILES or a name of `mechanism.GROUPS`). At most `mechanism.SHOWN` candidates:
    ``{"smiles", "origin": "by mechanism", "steps": [sentence, ...], "reason", "formula", "fragments",
    "weak_radicals", "suggested": False}``, best first; one found in a search that met a limit carries ``bound``.
    They are proposals for the comparison, unticked.
    """
    from .mechanism import search
    return search(composition, flask, fragments)["candidates"]


# ---- choosing from the pool ---------------------------------------------------------------------------

KIND = "candidate-proposals"
PROPOSAL_METHOD = "candidate-pool-textbook-v1"
POOL_SIZE = 1000    # structures made for one scheme
SHOWN = 3           # proposals shown for one unexplained mass, or for one family of look-alikes
CLOSE_SCORE = 1.    # without a mass a structure is shown only when its pattern score is at most this and no signal lacks a peak
FEWEST_SIGNALS = 2  # and when it predicts at least this many signals there: one cross-peak fits any stray peak
# A structure named for a group of signals (a library lookup) is shown only for a group of at least this many:
# all 91,000 entries, with a stricter rule for small groups. In a library of that size a group of two or three
# signals is held by some wrong compound more often than not.
FEWEST_GROUP_SIGNALS = 4


def dimer_only(ions) -> bool:
    """Whether a structure fits a mass only as a dimer ion ([2M+H]+, [2M+Na]+ ...). Such a fit is a
    weaker match and ranks below every structure that fits as one molecule; a fragment of about half the mass fitted
    317 only as [2M+H]+ on a real tube."""
    return bool(ions) and all(ion.startswith("[2M") for ion in ions)


def _apart(a, b, units):
    """Distance between two positions in units of the nominal prediction error of each coordinate."""
    return sum(((x - y) / unit) ** 2 for x, y, unit in zip(a, b, units)) ** .5


def _canonical(smiles):
    from rdkit import Chem
    molecule = Chem.MolFromSmiles(smiles or "")
    return Chem.MolToSmiles(molecule) if molecule is not None else None


def propose(reaction, captured, screen, predict_many, unexplained_mz=(), tolerance=.3, polarity=None, groups=(), modes=None,
            typed=False):
    """Up to `SHOWN` pool structures for each mass no listed compound explains and for each family the NMR rule accepts.

    ``groups`` brings in structures that did not come from the scheme: each is ``{"label", "positions": [[1H, 13C],
    ...], "candidates": [{"smiles", "source", "reason"}, ...]}``, a set of signals that another step has put together
    as one component and what a proposer (a library lookup) named for it, best first. They are shown apart, each
    with its group, for groups of at least `FEWEST_GROUP_SIGNALS` signals, up to `SHOWN` per group, judged beside the
    listed compounds like the structures of one mass. A compound of the residue table is left to that table, whose
    measured shifts decide whether it is seen; a listed compound is left out.

    ``predict_many(smiles, solvent)`` returns ``{"predicted": {smiles: {"molecule", "source"}}, "failed": {...}, "model"}``
    (`adapters.csp5.LocalCSP5Adapter.predict_many`). The structures of one mass are judged together beside the listed
    compounds by `screening_workflow._judge`, and ordered by pattern score. Without a mass the whole pool is judged in
    one call beside the list, because that rule's verdict on one structure depends on every other; a structure it
    accepts is shown when it predicts at least `FEWEST_SIGNALS` signals in its first spectrum, each has a peak, its
    pattern score is at most `CLOSE_SCORE`, and it predicts a signal that no found listed compound predicts. Nothing is added to the compound list here.
    ``modes`` gives the polarity ("+" or "-") of a mass whose run recorded it; any other mass is matched in ``polarity``.
    ``typed``: the masses were typed, not read from a run, so each is also tried as a molecule's own mass.
    """
    from rdkit import Chem
    from .ions import matches
    from .multispectral import pattern_match
    from .screening_workflow import (UNIQUE_UNITS, _judge, _signal_widths, hmbc_takes, ions_and_hmbc_positions, pattern_spectra,
                                     predicted_signals)

    listed = {_canonical(candidate.get("smiles")) for candidate in captured["candidates"]}
    made = pool(reaction, POOL_SIZE)
    entries = [entry for entry in made if entry["smiles"] not in listed]
    spectra = pattern_spectra(captured, screen.get("scans", []))
    result = {"method": PROPOSAL_METHOD, "pool": len(entries), "predicted": 0, "not_predicted": 0, "model": None,
              "compared_with": [kind for _, _, kind, _, _ in spectra], "masses": [], "families": [], "groups": []}
    solvent = (spectra[0][1].get("solvent") or spectra[0][1].get("metadata", {}).get("solvent")) if spectra else None
    at_mass = {float(mz): [] for mz in unexplained_mz}
    by_mode = {}
    for mz in at_mass:
        by_mode.setdefault((modes or {}).get(mz, polarity), []).append(mz)
    for entry in entries if at_mass else ():
        fits = [match for mode, masses in by_mode.items() for match in matches(entry["smiles"], masses, tolerance_da=tolerance, polarity=mode, neutral=typed)]
        for mz in at_mass:
            ions = [match["adduct"] for match in fits if match["mz"] == mz]
            if ions:
                at_mass[mz].append((entry, ions))
    predicted, failed = {}, {}
    if spectra and entries:
        # The whole pool is asked for, listed structures included, so that the same request recurs when the list changes.
        answer = predict_many([entry["smiles"] for entry in made], solvent)
        predicted = {smiles: item for smiles, item in answer["predicted"].items() if smiles not in listed}
        failed = {smiles: reason for smiles, reason in answer["failed"].items() if smiles not in listed}
        result.update(predicted=len(predicted), not_predicted=len(failed), model=answer.get("model"))
    by_id = {experiment["id"]: {"kind": kind, "units": units, "peaks": peaks} for _, experiment, kind, peaks, units in spectra}
    listed_rows = [{"candidate_id": row["candidate_id"], "patterns": row["patterns"]} for row in screen.get("results", []) if row.get("patterns")]
    charged, also_takes = ions_and_hmbc_positions(captured, spectra)
    listed_widths = {}   # each listed compound's signals with the model's own uncertainty, as the screen judged them
    for candidate in captured["candidates"]:
        record = captured["molecules"].get(candidate.get("molecule_id"))
        for _, experiment, kind, _, _ in spectra:
            source = captured["sources_by_experiment"][experiment["id"]].get(candidate["id"])
            if source:
                listed_widths.setdefault(candidate["id"], {})[experiment["id"]] = _signal_widths(
                    kind, source, predicted_signals(kind, record, source))

    found_listed = [row for row in screen.get("results", []) if row.get("patterns")
                    and ((row.get("distinct") or {}).get("status") == "found" or (row.get("distinct") or {}).get("fit"))]
    # The rule: a proposal must be found from a signal that no other listed compound already explains. A
    # listed compound explains the peaks it was matched to when the spectra speak for it (found, tentative or not told
    # apart), not when they rule it out. Found compounds only was too narrow: on the real tube that prompted the rule a
    # fragment kept "found" through a peak only the tentative starting material had.
    speaking = [row for row in screen.get("results", []) if row.get("patterns")
                and ((row.get("distinct") or {}).get("status") in ("found", "unclear", "indistinguishable")
                     or (row.get("distinct") or {}).get("fit"))]
    claimed = {}   # experiment -> the peaks those listed compounds were matched to
    for row in speaking:
        for eid, match in row["patterns"].items():
            claimed.setdefault(eid, set()).update(tuple(peak) for _, peak in match["assignments"])

    def own_signal(row):
        """Whether one of the signals a proposal is found from sits on a peak no listed compound the spectra speak for was matched to
        (a fragment was found from Boc and piperidine carbons the real compounds already explained)."""
        distinct = row.get("distinct") or {}
        for seen in distinct.get("seen", []):
            for eid, match in row.get("patterns", {}).items():
                if by_id[eid]["kind"] != seen["kind"]:
                    continue
                peaks = [peak for signal, peak in match["assignments"]
                         if len(signal) == len(seen["position"]) and all(abs(a - b) < 1e-9 for a, b in zip(signal, seen["position"]))]
                if any(tuple(peak) not in claimed.get(eid, set()) for peak in peaks):
                    return True
        return False

    def judged(members, known=None):
        """The rule's verdict on these structures, judged together and beside the listed compounds. A structure the
        rule calls found from signals that found listed compounds all explain is only tentative ("unclear")."""
        rows = [dict(row) for row in listed_rows]
        takes, ions, widths = dict(also_takes), set(charged), dict(listed_widths)
        for smiles in members:
            item, patterns = (known or predicted)[smiles], {}
            for _, experiment, kind, _, units in spectra:
                signals = predicted_signals(kind, item["molecule"], item["source"])
                widths.setdefault(smiles, {})[experiment["id"]] = _signal_widths(kind, item["source"], signals)
                match = pattern_match(signals, by_id[experiment["id"]]["peaks"], units)
                if match:
                    match.update(kind=kind, experiment_id=experiment["id"])
                    patterns[experiment["id"]] = match
            rows.append({"candidate_id": smiles, "patterns": patterns})
            takes[smiles] = {eid: hmbc_takes(item["molecule"], item["source"]) for eid, spectrum in by_id.items() if spectrum["kind"] == "HMBC"}
            if Chem.GetFormalCharge(Chem.MolFromSmiles(smiles)):
                ions.add(smiles)
        _judge(rows, by_id, {}, ions, takes, widths)
        for row in rows[len(listed_rows):]:
            distinct = row.get("distinct") or {}
            if distinct.get("status") == "found" and not own_signal(row):
                row["distinct"] = dict(distinct, status="unclear", explained_by_listed=True)
        return {row["candidate_id"]: row for row in rows[len(listed_rows):] if row.get("distinct")}

    def shown(entry, row, ions=()):
        """One proposal as it is saved: the structure, how it was made, and what the spectra say of it."""
        distinct = (row or {}).get("distinct") or {}
        first = next((match for match in (row or {}).get("patterns", {}).values() if match["kind"] != "HMBC"), None)
        return {"smiles": entry["smiles"], "source": entry["source"], "reason": entry["reason"], "ions": list(ions),
                "dimer_only": dimer_only(ions), "explained_by_listed": bool(distinct.get("explained_by_listed")),
                "status": distinct.get("status"), "seen": distinct.get("seen", [])[:3],
                "compared": first and {"kind": first["kind"], "matched": first["matched"], "total": first["total"], "score": first["score"]},
                "not_predicted": failed.get(entry["smiles"])}

    def score(row):
        first = next((match for match in (row or {}).get("patterns", {}).values() if match["kind"] != "HMBC"), None)
        return first["score"] if first else float("inf")

    by_smiles = {entry["smiles"]: entry for entry in entries}
    for mz, members in at_mass.items():
        rows = judged([entry["smiles"] for entry, _ in members if entry["smiles"] in predicted]) if spectra else {}
        ordered = sorted(members, key=lambda member: (dimer_only(member[1]), score(rows.get(member[0]["smiles"]))))   # the sort keeps the pool's order among equals
        result["masses"].append({"mz": mz, "at_this_mass": len(members),
                                 "proposals": [shown(entry, rows.get(entry["smiles"]), ions) for entry, ions in ordered[:SHOWN]]})
    # Without a mass: the whole pool judged beside the list. A structure the rule accepts is shown when it fits
    # closely (`shows`) and predicts something no found listed compound predicts; the structures it cannot be told
    # from are its family. One that cannot be told from a listed compound explains nothing new.
    rows = judged(list(predicted)) if spectra and predicted else {}
    listed_ids = {row["candidate_id"] for row in listed_rows}

    def signals(row, eid):
        match = row["patterns"].get(eid)
        return [] if not match else [signal for signal, _ in match["assignments"]] + list(match["missing"])

    def adds_nothing(row):
        """Every HSQC, 13C or COSY signal of this structure is also predicted by one found listed compound."""
        deciding = [eid for eid, spectrum in by_id.items() if spectrum["kind"] != "HMBC" and signals(row, eid)]
        return any(all(any(_apart(signal, other, by_id[eid]["units"]) <= UNIQUE_UNITS for other in signals(known, eid))
                       for eid in deciding for signal in signals(row, eid)) for known in found_listed) if deciding else True

    def shows(row):
        first = next((match for match in row["patterns"].values() if match["kind"] != "HMBC"), None)
        return bool(first) and first["total"] >= FEWEST_SIGNALS and first["matched"] == first["total"] and first["score"] <= CLOSE_SCORE

    family_of = {}
    for smiles, row in rows.items():
        distinct = row["distinct"]
        if ((distinct["status"] != "found" and not distinct.get("fit")) or listed_ids & set(distinct["shares_with"])
                or not shows(row) or adds_nothing(row)):
            continue
        members = {smiles, *(other for other in distinct["shares_with"] if other in rows)}
        for family in {id(found): found for member in members for found in [family_of.get(member)] if found}.values():
            members |= family
        for member in members:
            family_of[member] = members
    for members in {id(family): family for family in family_of.values()}.values():
        ordered = sorted((smiles for smiles in members if shows(rows[smiles])), key=lambda smiles: (score(rows[smiles]), smiles))
        result["families"].append({"size": len(members), "proposals": [shown(by_smiles[smiles], rows[smiles]) for smiles in ordered[:SHOWN]]})
    result["families"].sort(key=lambda family: family["proposals"][0]["compared"]["score"] if family["proposals"][0]["compared"] else 9.)
    # Structures named for a group of signals. They are not pool structures, so they are judged after the pool's own
    # call and never enter it.
    from .common_impurities import library
    measured = {_canonical(compound["smiles"]): compound["name"] for compound in library()["compounds"] if compound.get("smiles")}
    for group in groups:
        if len(group["positions"]) < FEWEST_GROUP_SIGNALS:
            continue
        named, left = [], []
        for candidate in group["candidates"]:
            smiles = _canonical(candidate.get("smiles"))
            if smiles is None or smiles in listed or any(smiles == entry["smiles"] for entry in named):
                continue
            if smiles in measured:
                left.append(measured[smiles])
            elif len(named) < SHOWN:
                named.append({**candidate, "smiles": smiles})
        answer = predict_many([entry["smiles"] for entry in named], solvent) if spectra and named else {"predicted": {}, "failed": {}}
        failed.update(answer["failed"])
        rows = judged([entry["smiles"] for entry in named if entry["smiles"] in answer["predicted"]], answer["predicted"]) if spectra else {}
        result["groups"].append({"label": group["label"], "positions": [list(position) for position in group["positions"]],
                                 "left_to_residue_table": left, "proposals": [shown(entry, rows.get(entry["smiles"])) for entry in named]})
    return result


# ---- kept with the project ----------------------------------------------------------------------------

PREDICTIONS = "candidate-pool-predictions"


def _key(screen, reaction, unexplained_mz, tolerance, polarity, modes=None, typed=False):
    from .models import input_hash
    return input_hash({"method": PROPOSAL_METHOD, "screen": screen["input_hash"], "size": POOL_SIZE,
                       "reaction": {name: list(reaction.get(name) or []) for name in ("reactants", "reagents", "products")},
                       "masses": sorted(round(float(mz), 4) for mz in unexplained_mz), "tolerance": tolerance, "polarity": polarity,
                       **({"modes": sorted(modes.items())} if modes else {}), **({"typed": True} if typed else {})})


def inputs(store, screen):
    """What proposals are made for, read from the project: the scheme and the masses no listed compound explains.

    None when the project has no scheme or no screen.
    """
    from .ions import polarity_setting
    from .lcms import combine, unexplained_masses
    from .providers import load_settings

    reactions = store.list("reaction")
    if not reactions or not screen or not screen.get("input_hash"):
        return None
    settings = load_settings(store)
    tolerance, polarity, unexplained, modes = float(settings.get("mz_tolerance_da", .3)), polarity_setting(settings), [], {}
    if settings.get("observed_mz"):
        rows = {row["candidate_id"]: row for row in screen.get("results", [])}
        combined = combine([(item["id"], item["name"], item.get("smiles")) for item in store.list("candidate")], rows,
                           settings["observed_mz"], tolerance, settings.get("lcms_peaks", ()), polarity)
        unexplained, modes = unexplained_masses(combined)   # of a run: the groups large enough, each ion in the mode it was recorded in
    typed = bool(settings.get("observed_mz")) and not settings.get("lcms_peaks")
    return {"reaction": reactions[-1], "unexplained_mz": unexplained, "tolerance": tolerance, "polarity": polarity,
            **({"modes": modes} if modes else {}), **({"typed": True} if typed else {})}


def current(store, screen):
    """The saved proposals for this screen, scheme and set of unexplained masses, or None; never computes."""
    wanted = inputs(store, screen)
    if not wanted:
        return None
    saved = store.list(KIND, input_hash=_key(screen, **wanted))
    return saved[-1] if saved else None


def compute(store, captured, screen, predict_many, groups=()):
    """`propose` for the project as it stands, saved under the screen's key; None without a scheme.

    The pool's predictions are kept with the project too, so a changed compound list predicts nothing again.
    ``groups`` goes to `propose`; what makes them must depend only on what the screen was computed from, because the
    record is found again by the screen's key.
    """
    import json
    from .models import input_hash, timestamp

    wanted = inputs(store, screen)
    if not wanted:
        return None
    key = _key(screen, **wanted)
    saved = store.list(KIND, input_hash=key)
    if saved:
        return saved[-1]

    def remembered(smiles, solvent):
        request = input_hash({"method": PROPOSAL_METHOD, "solvent": solvent, "smiles": sorted(smiles)})
        kept = store.list(PREDICTIONS, input_hash=request)
        if kept:
            return json.loads(store.read_artifact(kept[-1]["artifact_hash"]).decode("utf-8"))
        answer = predict_many(smiles, solvent)
        with store.transaction():
            digest = store.write_artifact(json.dumps(answer).encode("utf-8"), ".json")
            store.put(PREDICTIONS, {"id": PREDICTIONS + "-" + request, "input_hash": request, "artifact_hash": digest,
                                    "model": answer.get("model"), "structures": len(answer["predicted"]), "created_at": timestamp()})
        return answer

    record = {"id": KIND + "-" + key, "input_hash": key, "screen_id": screen["id"], "created_at": timestamp(),
              **propose(wanted["reaction"], captured, screen, remembered, wanted["unexplained_mz"], wanted["tolerance"], wanted["polarity"],
                        groups, wanted.get("modes"), wanted.get("typed", False))}
    with store.transaction():
        store.put(KIND, record)
    return record


def proposals(record):
    """Every proposal of a record in the order it is shown, each with ``index`` (its place in that order), its group and
    its ``kind``: "mass" and "family" come from the pool, "signal group" from a proposer that started from signals."""
    found = []
    for mass in (record or {}).get("masses", []):
        found += [dict(item, group=f"m/z {mass['mz']:g}", kind="mass") for item in mass["proposals"]]
    for family in (record or {}).get("families", []):
        found += [dict(item, group="NMR signals no listed compound explains", kind="family") for item in family["proposals"]]
    for group in (record or {}).get("groups", []):
        found += [dict(item, group=f"the {len(group['positions'])} signals grouped as {group['label']}", kind="signal group") for item in group["proposals"]]
    return [dict(item, index=index) for index, item in enumerate(found)]


def _nmr_text(item):
    compared = item.get("compared")
    if item.get("not_predicted"):
        return "NMR: not compared (" + item["not_predicted"].rstrip(".") + ")."
    if not compared:
        return "NMR: not compared; the sample has no HSQC, ¹³C or COSY spectrum to compare a structure with."
    seen = "; ".join(f"{entry['kind']} " + " / ".join(f"{value:.2f}" if index == 0 and entry["kind"] != "13C" else f"{value:.1f}"
                                                      for index, value in enumerate(entry["position"])) + " ppm" for entry in item.get("seen", []))
    words = {"found": "found" + (f" by {seen}" if seen else ""), "indistinguishable": "fits, and cannot be told from look-alikes",
             "unclear": "unclear: some of its signals have peaks, not enough to say", "not_found": "its signals are not seen"}
    if item.get("explained_by_listed"):
        words["unclear"] = "unclear: every peak it is seen by is also explained by a compound on the list"
    return (f"NMR: {words.get(item.get('status'), 'not judged')} ({compared['matched']} of {compared['total']} predicted "
            f"{compared['kind']} signals have a peak).")
