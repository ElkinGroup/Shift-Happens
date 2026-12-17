"""From a composition to structures, by elementary steps: a search, not a reaction prediction model.

`candidate_pool.compositions` writes a mass that no candidate explains as a sum of the flask's units ("solvent +
alkene + arene, less two hydrogens"). `search` asks which structures of exactly that formula the units can reach in
at most `DEPTH` elementary steps, and returns them with the steps written out. Structures are proposed only for a
composition the data demand, so no rule here adds to the checklist or the pool (compositions
only, over always-on rules for the same steps).

A step is a general template over functional groups (`STEPS`): how a radical forms, what a radical does, and what
a nucleophile, an electrophile, water or air do. A radical is written as a carbon bonded to a marker atom ("*"), so
that every step is one reaction SMARTS. A step is applied only under its condition (`reaction_candidates.CONDITIONS`):
radical steps under light, a drawn photocatalyst, a named initiator, a peroxide with a redox metal or a
polyoxometalate; steps of a nitrosating or activating agent when it is named or drawn.

The search goes round by round from the units, each species keeping the steps that made it and the units it used;
it stops at `DEPTH` different steps, `MOST_INTERMEDIATES` species or `SECONDS`, and says which bound it met.
Nothing here is evidence that a structure is present.
"""
from __future__ import annotations

import re
import time
from collections import Counter
from functools import lru_cache

from .reaction_candidates import (BOND_FORMING, DIAZONIUM_FATES, MOST_PER_MATCH, REAGENT_ACTIONS, SIDE_REACTIONS, WIDER_REACTIONS,
                                  _organic_parts, _rule, named_conditions, reacting_reagents, table_name)

DEPTH = 3                   # different steps from the units to a structure
MOST_INTERMEDIATES = 3000   # species kept in one search
SECONDS = 10.               # time one search may take
SHOWN = 5                   # structures returned for one composition
ORIGIN = "by mechanism"

# A radical step needs one of these (the last two: a peroxide with a metal, and polyoxometalates).
_RADICAL = ("light", "radical initiator", "peroxide with a redox metal", "polyoxometalate")
_POOR_RING_CH = "[cH;$(c:c-[$(C#N),$(C=O),$([N+](=O)[O-]),$(C(F)(F)F),$(S(=O)=O)]),$(c:[nX2]),$(c:c:c:[nX2]):2]"
_POOR_RING_CN = ("[c;$(c:c-[$(C#N),$(C=O),$([N+](=O)[O-]),$(S(=O)=O)]),$(c:c:c:c-[$(C#N),$(C=O),$([N+](=O)[O-]),$(S(=O)=O)]),"
                 "$(c:[nX2]),$(c:c:c:[nX2]):2][CX2]#[NX1]")
_ACTIVATED_CH = "[cH;$([cH]:c-[NX3,OX2]),$([cH]:c:c:c-[NX3,OX2]):3]"

# (kind, the conditions that allow it: any one of a tuple, every one of a frozenset, () = always; reaction SMARTS; the
# step in words, {0} and {1} standing for its reactants). Kinds: "radical from" makes a radical of a closed-shell
# species; "radical" has a radical as its first reactant and a closed-shell species, or for a coupling a second
# radical, as its other; "polar" has closed-shell reactants only. The condition stands on the step that makes a
# radical: once there, a radical reacts without one.
STEPS = [
    ("radical from", _RADICAL, "[CX4;!H0:1][NX3;$(N([#6])([#6])[#6]),$(N(c)[#6]),$(NC=O):2]>>[#0][C:1][N:2]",
     "Oxidation next to nitrogen (an electron and a proton, or a hydrogen atom) turns {0} into its alpha-amino radical."),
    ("radical from", _RADICAL, "[CX4:1]C(=O)[OX1-,OX2H1]>>[#0][C:1]",
     "{0}, as its carboxylate, loses an electron and carbon dioxide: the alkyl radical."),
    ("radical from", _RADICAL, "[CX4;!H0;$(C-c),$(C-C=C):1]>>[#0][C:1]",
     "A hydrogen atom is abstracted from {0} at a benzylic or allylic carbon."),
    # apart from the benzylic and allylic carbons, so that a coupling at the carbinol carbon (a pinacol) is a kind of
    # its own when the structures of one composition are cut to `SHOWN`
    ("radical from", _RADICAL, "[CX4;!H0;$(C-[OX2]);!$(C-c);!$(C-C=C):1]>>[#0][C:1]",
     "A hydrogen atom is abstracted from {0} at the carbon that bears its oxygen (an alcohol's or an ether's)."),
    ("radical from", _RADICAL, "[CX3;!$(C[#7,#8,#16]):1]=[OX1:2]>>[#0][C:1][OH:2]",
     "The carbonyl group of {0} takes a hydrogen atom (or an electron, then a proton): the ketyl radical."),
    ("radical from", _RADICAL, "[CX3:1]=[CX3:2]>>[C:1][C:2][#0]",
     "A hydrogen atom adds to the alkene of {0} (or an electron, then a proton), leaving the more stabilized radical."),
    ("radical from", (), "[c:1][N+]#N>>[c:1][#0]", "{0} takes an electron and loses nitrogen: the aryl radical."),
    ("radical", (), "[#6:1][#0].[CX3:2]=[CX3:3]>>[*:1][C:2][C:3][#0]",
     "{0} adds to the alkene of {1}, at the carbon that leaves the more stabilized radical."),
    ("radical", (), "[#6:1][#0].[#6:2][#0]>>[*:1][*:2]", "{0} and {1} couple, radical with radical."),
    ("radical", (), "[#6:1][#0]." + _POOR_RING_CN + ">>[*:1][c:2]",
     "{0} takes the place of a cyano group on the electron-poor ring of {1} (it adds at that carbon, and cyanide leaves)."),
    ("radical", (), "[#6:1][#0]." + _POOR_RING_CH + ">>[*:1][c:2]",
     "{0} adds to a C-H carbon of the electron-poor ring of {1}, and the ring loses a hydrogen atom."),
    ("radical", (), "[#6:1][#0]>>[*:1]", "{0} takes a hydrogen atom (or an electron, then a proton): the saturated product."),
    ("radical", (), "[#0][C:1][CX4;!H0:2]>>[C:1]=[C:2]", "{0} loses a hydrogen atom from the next carbon: the alkene."),
    ("radical", (), "[#0][C:1]>>[C:1]O", "{0} is trapped by oxygen and ends as the alcohol."),
    ("radical", (), "[#0][C;!H0:1]>>[C:1]=O", "{0} is trapped by oxygen and ends as the carbonyl compound."),
    ("radical", (), "[#0][C:1][NX3:2]>>[C:1]=[N+:2]", "A second oxidation turns {0} into the iminium ion."),
    ("polar", (), "[#7,#8;!H0;+0;!$(*C=O);!$([#8][!#6]):3].[CX3:1]=[NX3+:2]>>[*:3][C:1][N+0:2]", "The N-H or O-H of {0} adds to the iminium carbon of {1}."),
    ("polar", (), _ACTIVATED_CH + ".[CX3:1]=[NX3+:2]>>[c:3][C:1][N+0:2]", "The electron-rich ring of {0} adds to the iminium carbon of {1}."),
    ("polar", (), "[CX3:1]=[NX3+:2]>>O[C:1][N+0:2]", "Water adds to the iminium carbon of {0}."),
    ("polar", (), "[CX3:1]=[NX3+:2]>>[C:1]=O.[N+0:2]", "Water cleaves {0} to the carbonyl compound and the amine (dealkylation at nitrogen)."),
    ("polar", (), "[CX3:1]=[NX2:2]>>[C:1]=O.[N:2]", "Water cleaves the imine {0} to the carbonyl compound and the amine."),
    ("polar", (), "[NX3;H2;!$(NC=O):1].[CX3;!$(C[#7,#8,#16]):2]=[OX1]>>[N:1]=[C:2]", "The amine {0} condenses with the carbonyl group of {1}, with loss of water."),
    ("polar", (), "[OX2H,SX2H:1].[CX3;!$(C[#7,#8]):2]=[CX3:3][$(C=O),$(C#N),$(S=O):4]>>[*:1][C:2][C:3][*:4]",
     "The O-H or S-H of {0} adds to the electron-poor alkene of {1}."),
    ("polar", (), "[c:1][N+:2]#[N:3]." + _ACTIVATED_CH.replace(":3]", ":4]") + ">>[c:1][N+0:2]=[N:3][c:4]",
     "The diazonium ion {0} couples with the electron-rich ring of {1}: the azo compound."),
    ("polar", (), "[c:1][N+:2]#[N:3].[NX3;!H0;!$(NC=O):4]>>[c:1][N+0:2]=[N:3][N:4]", "The diazonium ion {0} takes the amine {1}: the triazene."),
]
# Steps the checklist's tables already hold, taken by name with the conditions that allow each here.
_BOND_FORMING = {"Amide coupling": ("acyl activating",), "Esterification": ("acid", "acyl activating"), "Reductive amination": ("hydride",),
                 "Aryl-aryl coupling": ("palladium",), "Boron homocoupling": ("palladium",), "Halide homocoupling": ("palladium",)}
_FROM_TABLES = ("Ester hydrolysis", "Acid chloride hydrolysis", "Alcohol dehydration", "Aldehyde oxidation", "Amide hydrolysis",
                "Acetal hydrolysis", "Elimination", "Decarboxylation", "Sulfide oxidation")
_AIR = ("light", "oxidant")
STEPS += [("polar", _BOND_FORMING.get(name, ()), smarts, name + ": {0} with {1}.") for name, smarts in BOND_FORMING]
STEPS += [("polar", frozenset(needs), smarts, reason.rstrip(".") + " (on {0}).") for _, needs, smarts, reason in REAGENT_ACTIONS + DIAZONIUM_FATES if needs]
STEPS += [("polar", _AIR if name == "Sulfide oxidation" else tuple(promoted or ()), smarts, reason.rstrip(".") + " (on {0}).")
          for name, smarts, reason, promoted in SIDE_REACTIONS + WIDER_REACTIONS if name in _FROM_TABLES]

# What a fragment may be called instead of being written as SMARTS.
GROUPS = {"methyl": "[CH3]", "ethyl": "[CH2][CH3]", "n-propyl": "[CH2][CH2][CH3]", "isopropyl": "[CH]([CH3])[CH3]",
          "tert-butyl": "C([CH3])([CH3])[CH3]", "phenyl": "c1ccccc1", "vinyl": "[CH]=[CH2]", "aldehyde": "[CX3H1]=O"}
_STABILIZED = "[#6;$([#6]-[c,$(C=C),$(C=O),$(C#N),#7,#8,#16]),$([CX4]([#6])([#6])[#6]);!c][#0]"   # benzylic, allylic, beside C=O, CN, N, O or S, or tertiary


@lru_cache(maxsize=32768)
def _mol_meta(smiles: str):
    """Cached RDKit molecule + radical/stabilization/charge/formula metadata for one canonical SMILES."""
    from rdkit import Chem
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    marker = _cached_smarts("[#0]")
    stabilized = _cached_smarts(_STABILIZED)
    radicals = len(mol.GetSubstructMatches(marker))
    is_stab = bool(radicals) and mol.HasSubstructMatch(stabilized)
    return mol, radicals, is_stab, Chem.GetFormalCharge(mol)


@lru_cache(maxsize=64)
def _cached_smarts(smarts: str):
    from rdkit import Chem
    return Chem.MolFromSmarts(smarts)


@lru_cache(maxsize=65536)
def _run_smiles(smarts: str, smi_a: str, smi_b: str = "") -> tuple[tuple[str, ...], ...]:
    """Memoized SMARTS reaction execution returning canonical sanitized product SMILES tuples."""
    from rdkit import Chem
    ma = _mol_meta(smi_a)
    if ma is None:
        return ()
    mols = [ma[0]]
    if smi_b:
        mb = _mol_meta(smi_b)
        if mb is None:
            return ()
        mols.append(mb[0])
    outcomes = []
    for outcome in _rule(smarts).RunReactants(tuple(mols), maxProducts=MOST_PER_MATCH):
        try:
            smis = []
            for product in outcome:
                Chem.SanitizeMol(product)
                smis.append(Chem.MolToSmiles(product))
            outcomes.append(tuple(smis))
        except Exception:
            continue
    return tuple(outcomes)


def _run(smarts: str, molecules) -> list[list]:
    """Each outcome of one step as its valid product molecules (a marker atom stands for the unpaired electron)."""
    from rdkit import Chem

    outcomes = []
    for outcome in _rule(smarts).RunReactants(tuple(molecules), maxProducts=MOST_PER_MATCH):
        try:
            for product in outcome:
                Chem.SanitizeMol(product)
        except Exception:   # the step does not make sense on this structure
            continue
        outcomes.append(list(outcome))
    return outcomes


def _formula(text: str) -> Counter:
    return Counter({element: int(count or 1) for element, count in re.findall(r"([A-Z][a-z]?)(\d*)", text)})


def search(composition: dict, flask: dict, fragments=(), depth: int = DEPTH, most: int = MOST_INTERMEDIATES, seconds: float = SECONDS) -> dict:
    """The structures of a composition's formula that its units reach in at most ``depth`` steps.

    ``composition`` is one entry of `candidate_pool.compositions`: its ``formula`` is the target, its ``parts`` are
    the units to start from (the whole compound when a unit is the arene of one). With a CH2 in its ``changes`` each
    other species of the flask may be used once as well: the carbon has to come from somewhere (acetate gives the
    methyl radical). Without ``parts`` every species of the flask may be used. ``flask`` is the reaction record;
    ``fragments`` are substructures the spectra show, as SMARTS, SMILES or a name of `GROUPS`.

    Returns ``{"candidates", "bound", "intermediates", "seconds"}``. A candidate is ``{"smiles", "origin": "by
    mechanism", "steps": [sentence, ...], "reason", "formula", "fragments", "weak_radicals", "suggested": False}``:
    ``fragments`` is how many of the given fragments it holds and ``weak_radicals`` how many of its steps pass
    through a radical that nothing stabilizes. Order: most fragments, fewest steps, fewest such radicals, fewest
    couplings of two radicals, then the order of `STEPS`. At most `SHOWN` are returned, in that order, chosen so that
    each kind of site a radical was made at (next to nitrogen, benzylic, at the carbon that bears oxygen, the ketyl...)
    has one structure before any kind has a second: with ten couplings of one composition, the five at the first two
    kinds had left out the pinacol. ``bound`` is "" or the sentence saying which limit ended the search before it was complete.
    """
    from rdkit import Chem, rdBase
    from rdkit.Chem import rdMolDescriptors
    from .common_impurities import name_of

    started = time.monotonic()
    target = _formula(composition["formula"])
    named = named_conditions(flask)
    rules = [(kind, _rule(smarts).GetNumReactantTemplates(), smarts, words) for kind, needs, smarts, words in STEPS
             if (all if isinstance(needs, frozenset) else any)(named[condition] for condition in needs) or not needs]
    def flat(compounds):
        return {Chem.MolToSmiles(part, isomericSmiles=False): None for smiles in compounds for part in _organic_parts(smiles)}

    put_in = flat([*flask.get("reactants", []), *reacting_reagents(flask)])   # what went into the flask
    drawn = {**put_in, **flat([*flask.get("products", []), *flask.get("found", [])])}   # and what is already listed
    parts = composition.get("parts")
    if parts:
        allowed = Counter()
        for part in parts:
            allowed[Chem.MolToSmiles(Chem.MolFromSmiles(part.get("of") or part["smiles"]), isomericSmiles=False)] += part["count"]
        needed = Counter(allowed)
        if (composition.get("changes") or {}).get("CH2"):   # the carbon comes from what was put in, not from a product
            allowed.update({smiles: 1 for smiles in put_in if smiles not in allowed})
    else:
        allowed, needed = Counter({smiles: 3 for smiles in put_in}), Counter()

    def species_smi(smiles: str, used, steps, weak, label=None):
        if len(steps) > depth or any(count > allowed[unit] for unit, count in used.items()):
            return None
        meta = _mol_meta(smiles)
        if meta is None:
            return None
        mol, radicals, is_stab, _ = meta
        if radicals > 1:
            return None
        return {"mol": mol, "smiles": smiles, "used": used, "steps": steps, "radical": bool(radicals),
                "weak": weak + (1 if radicals and not is_stab else 0), "label": label,
                "stable": is_stab, "key": (smiles, tuple(sorted(used.items())))}

    def label(item):
        if item["label"]:
            return item["label"]
        kind = "radical" if item["radical"] else "ion" if Chem.GetFormalCharge(item["mol"]) else "product"
        names = [(f"{count} " if count > 1 else "") + unit_names[unit] for unit, count in item["used"].items()]
        return f"the {kind} from " + " and ".join(names)

    known, bound, place, unit_names = {}, "", {}, {}   # place: each step sentence's place in `STEPS`
    for smiles in allowed:
        unit_names[smiles] = name_of(smiles) or table_name(smiles) or rdMolDescriptors.CalcMolFormula(Chem.MolFromSmiles(smiles))
        unit = species_smi(smiles, Counter({smiles: 1}), (), 0, unit_names[smiles])
        known[unit["key"]] = unit
    frontier = list(known)

    def keep_smi(smiles: str, used, steps, weak, new):
        item = species_smi(smiles, used, steps, weak)
        if item is None:
            return
        old = known.get(item["key"])
        if old is None or (len(item["steps"]), item["weak"]) < (len(old["steps"]), old["weak"]):
            known[item["key"]] = item
            new.add(item["key"])

    for step_idx in range(depth):
        new = set()
        last_step = (step_idx == depth - 1)
        for number, (kind, takes, smarts, words) in enumerate(rules):
            if last_step and kind == "radical from":
                continue   # a radical made on the final step cannot couple or abstract before return
            first = [known[key] for key in frontier if known[key]["radical"] == (kind == "radical")]
            others = [item for item in known.values() if kind != "radical from"] if takes == 2 else [None]
            pairs = [(a, b) for a in first for b in others] + (
                [(a, known[key]) for a in known.values() if a["radical"] == (kind == "radical") and a["key"] not in frontier
                 for key in frontier] if takes == 2 else [])
            for a, b in pairs:
                if b is not None and (b["radical"] and "couple" not in words or any(   # together they would use a unit too often
                        count + b["used"][unit] > allowed[unit] for unit, count in a["used"].items())):
                    continue
                if len(known) + len(new) > most or time.monotonic() - started > seconds:
                    bound = (f"The search stopped at {most} intermediates" if len(known) + len(new) > most else
                             f"The search stopped after {seconds:g} s") + "; structures that need more may be missing."
                    break
                outcomes = _run_smiles(smarts, a["smiles"], b["smiles"] if b else "")
                if not outcomes:   # most pairs do not react: the step's sentence is written only for those that do
                    continue
                sentence = words.format(label(a), label(b) if b else "")
                if b is not None and a["key"] == b["key"] and "couple" in words:
                    sentence = f"Two of {label(a).replace('the radical', 'the radicals', 1)} couple, radical with radical."
                sentence = sentence[:1].upper() + sentence[1:]
                place.setdefault(sentence, number)
                steps = a["steps"] + tuple(step for step in (b["steps"] if b else ()) if step not in a["steps"])
                steps += (sentence,) if sentence not in steps else ()
                used = a["used"] + (b["used"] if b else Counter())
                weak = max(a["weak"], b["weak"] if b else 0) if b is None or a["key"] == b["key"] else a["weak"] + b["weak"]
                if "more stabilized radical" in words:   # of the two ends of an alkene, the one that leaves the better radical
                    outcomes = tuple(outcome for outcome in outcomes if (_mol_meta(outcome[0]) or (None, 0, False, 0))[2]) or outcomes
                for prod_smi in (prod_smi for outcome in outcomes for prod_smi in outcome):
                    keep_smi(prod_smi, used, steps, weak, new)
            if bound:
                break
        frontier = sorted(new)   # a set iterates in hash order: the steps of equal paths, and their order, came out per process
        if bound or not frontier:
            break

    wanted = []
    with rdBase.BlockLogs():   # a fragment that is neither SMARTS nor SMILES is left out, not printed by RDKit
        for text in fragments:
            pattern = Chem.MolFromSmarts(GROUPS.get(str(text).lower(), str(text))) or Chem.MolFromSmiles(str(text))
            if pattern is not None:
                wanted.append(pattern)
    found = []
    for item in known.values():
        mol = item["mol"]
        if (not item["steps"] or item["radical"] or Chem.GetFormalCharge(mol) or item["smiles"] in drawn
                or any(item["used"][unit] != count for unit, count in needed.items())
                or _formula(rdMolDescriptors.CalcMolFormula(mol)) != target):
            continue
        held = sum(mol.HasSubstructMatch(pattern) for pattern in wanted)
        found.append({"smiles": item["smiles"], "origin": ORIGIN, "steps": list(item["steps"]),
                      "reason": f"By mechanism, for {composition.get('text') or composition['formula']}: "
                                + " ".join(f"({number}) {step}" for number, step in enumerate(item["steps"], 1)),
                      "formula": composition["formula"], "fragments": held, "weak_radicals": item["weak"], "suggested": False})
    # Then a path in which two short-lived radicals must meet stands after one that needs no such meeting, and last
    # the order of `STEPS` decides, which lists the more usual way to a radical first.
    found.sort(key=lambda item: (-item["fragments"], len(item["steps"]), item["weak_radicals"],
                                 sum("radical with radical" in step for step in item["steps"]),
                                 sorted(place[step] for step in item["steps"]), item["smiles"]))
    found = list({item["smiles"]: item for item in reversed(found)}.values())[::-1]   # a structure once, by its best path
    if bound:
        for item in found:
            item["bound"] = bound
    chosen, covered = [], set()
    for number, item in enumerate(found):   # the best one, then one for each kind of radical site not yet shown
        sites = {place[step] for step in item["steps"] if rules[place[step]][0] == "radical from"}
        if len(chosen) < SHOWN and (number == 0 or not sites <= covered):
            chosen.append(number)
            covered |= sites
    chosen += [number for number in range(len(found)) if number not in chosen][:SHOWN - len(chosen)]
    return {"candidates": [found[number] for number in sorted(chosen)], "bound": bound, "intermediates": len(known),
            "seconds": round(time.monotonic() - started, 2)}
