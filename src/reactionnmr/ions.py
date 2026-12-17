"""The ions a compound can give in electrospray LC-MS, and the isotope pattern each should show.

A compound is matched by its family of ions: common adducts of one or two molecules, a doubly
protonated ion for larger molecules with two or more nitrogens, in-source losses that its own
functional groups allow (from [M+H]+, or from [M-H]- in negative mode), and the fragment cations of
trityl, benzyl, PMB and Fmoc groups. A structure drawn as an ion, or as a salt with its counter-ion,
is matched as the ions themselves. The isotope
pattern follows from the elemental composition; chlorine, bromine and sulfur give the M+2 and M+4
peaks that make a pattern informative at unit resolution.
"""
from __future__ import annotations

import re
from collections import Counter
from functools import lru_cache

PROTON = 1.007276
MASS = {"H": 1.0078250, "D": 2.0141018, "T": 3.0160493, "B": 11.0093054, "C": 12.0, "N": 14.0030740,
        "O": 15.9949146, "F": 18.9984032, "Na": 22.9897693, "Si": 27.9769265, "P": 30.9737616,
        "S": 31.9720710, "Cl": 34.9688527, "K": 38.9637064, "Br": 78.9183371, "I": 126.904473}
# (label, molecules, charge, polarity, change in composition, change in mass of the neutral molecules; electron mass included)
ADDUCTS = (
    ("[M+H]+", 1, 1, "+", {"H": 1}, PROTON),
    ("[M+NH4]+", 1, 1, "+", {"N": 1, "H": 4}, 18.033823),
    ("[M+Na]+", 1, 1, "+", {"Na": 1}, 22.989221),
    ("[M+K]+", 1, 1, "+", {"K": 1}, 38.963158),
    ("[M+2H]2+", 1, 2, "+", {"H": 2}, 2 * PROTON),
    ("[2M+H]+", 2, 1, "+", {"H": 1}, PROTON),
    ("[2M+NH4]+", 2, 1, "+", {"N": 1, "H": 4}, 18.033823),
    ("[2M+Na]+", 2, 1, "+", {"Na": 1}, 22.989221),
    ("[M-H]-", 1, 1, "-", {"H": -1}, -PROTON),
    ("[M+Cl]-", 1, 1, "-", {"Cl": 1}, 34.969402),
    ("[M+HCOO]-", 1, 1, "-", {"C": 1, "H": 1, "O": 2}, 44.998201),
    ("[M+CH3COO]-", 1, 1, "-", {"C": 2, "H": 3, "O": 2}, 59.013851),
    ("[2M-H]-", 2, 1, "-", {"H": -1}, -PROTON),
)
# In-source losses in electrospray that a group of the molecule allows, each an established one for that group:
# (ion label, SMARTS of the group, composition lost). A "+" ion loses it from [M+H]+, a "-" ion from [M-H]-. Labels
# name the neutral by formula, so two groups that lose one neutral give one ion (TES and TBS ethers, methyl ester and ether).
LOSSES = (
    ("[M+H-H2O]+", "[CX4][OX2H]", {"H": 2, "O": 1}),   # an alcohol leaves as water, the carbocation remains (tertiary,
    # benzylic and allylic most readily; a hemiacetal's OH too, to the oxocarbenium ion)
    ("[M+H-NH3]+", "[NX3H2][CX4]", {"N": 1, "H": 3}),   # a primary alkylamine (an aniline does not)
    ("[M+H-CH4O]+", "[CX4][OX2][CH3]", {"C": 1, "H": 4, "O": 1}),   # methanol: an alkyl methyl ether, a methyl acetal, MOM
    ("[M+H-CH4O]+", "[CX3](=O)[OX2][CH3]", {"C": 1, "H": 4, "O": 1}),   # methanol: a methyl ester, to the acylium ion
    ("[M+H-C2H6O]+", "[CX4]([OX2][CH2][CH3])[OX2][CX4]", {"C": 2, "H": 6, "O": 1}),   # ethanol: an ethyl acetal or ketal
    ("[M+H-C4H8]+", "[OX2H0]C([CH3])([CH3])[CH3]", {"C": 4, "H": 8}),   # isobutene: a t-butyl ester, ether or carbamate (Boc)
    ("[M+H-C5H8O2]+", "[NX3]C(=O)OC([CH3])([CH3])[CH3]", {"C": 5, "H": 8, "O": 2}),   # Boc: isobutene and CO2, the free amine
    ("[M+H-C5H8O]+", "[OX2H0][CH1]1OCCCC1", {"C": 5, "H": 8, "O": 1}),   # THP ether: dihydropyran
    ("[M+H-C7H8O]+", "[NX3]C(=O)O[CH2]c1ccccc1", {"C": 7, "H": 8, "O": 1}),   # Cbz: benzyl alcohol
    ("[M+H-C14H10]+", "[NX3]C(=O)O[CH2][CH1]1c2ccccc2-c2ccccc21", {"C": 14, "H": 10}),   # Fmoc: dibenzofulvene
    ("[M+H-C15H10O2]+", "[NX3]C(=O)O[CH2][CH1]1c2ccccc2-c2ccccc21", {"C": 15, "H": 10, "O": 2}),   # Fmoc: and CO2, the free amine
    ("[M+H-C3H10OSi]+", "[OX2][Si]([CH3])([CH3])[CH3]", {"C": 3, "H": 10, "O": 1, "Si": 1}),   # TMS ether: TMSOH
    ("[M+H-C6H16OSi]+", "[OX2][Si]([CH2][CH3])([CH2][CH3])[CH2][CH3]", {"C": 6, "H": 16, "O": 1, "Si": 1}),   # TES ether: TESOH
    ("[M+H-C6H16OSi]+", "[OX2][Si]([CH3])([CH3])C([CH3])([CH3])[CH3]", {"C": 6, "H": 16, "O": 1, "Si": 1}),   # TBS ether: TBSOH
    ("[M+H-C9H22OSi]+", "[OX2][Si]([CH1]([CH3])[CH3])([CH1]([CH3])[CH3])[CH1]([CH3])[CH3]", {"C": 9, "H": 22, "O": 1, "Si": 1}),   # TIPS: TIPSOH
    ("[M+H-C16H20OSi]+", "[OX2][Si](c1ccccc1)(c1ccccc1)C([CH3])([CH3])[CH3]", {"C": 16, "H": 20, "O": 1, "Si": 1}),   # TBDPS: TBDPSOH
    ("[M-H-CO2]-", "[CX3](=O)[OX2H1]", {"C": 1, "O": 2}),   # a carboxylic acid's carboxylate: decarboxylation
)
# Fragment cations of a group, whatever the rest of the molecule: (label, SMARTS, composition of the cation)
CATIONS = (
    ("trityl cation", "[CX4](c1ccccc1)(c1ccccc1)c1ccccc1", {"C": 19, "H": 15}),
    ("tropylium (benzyl)", "[CH2](c1ccccc1)[O,N,S]", {"C": 7, "H": 7}),
    ("PMB cation", "[CH2](c1ccc(O[CH3])cc1)[O,N,S]", {"C": 8, "H": 9, "O": 1}),
    ("fluorenylmethyl cation (Fmoc)", "[CH2]([CH1]1c2ccccc2-c2ccccc21)O", {"C": 14, "H": 11}),
)
# 70 eV EI radical / neutral losses from M+ (M radical cation): (label, SMARTS, composition lost)
EI_LOSSES = (
    ("-H", "[#6H,OH,NH]", {"H": 1}),
    ("-CH3", "[CH3]", {"C": 1, "H": 3}),
    ("-OH", "[OX2H]", {"O": 1, "H": 1}),
    ("-H2O", "[CX4][OX2H]", {"H": 2, "O": 1}),
    ("-CO", "[#6]=[OX1]", {"C": 1, "O": 1}),
    ("-C2H4", "[CH2][CH3]", {"C": 2, "H": 4}),
    ("-CHO", "[CX3H1]=O", {"C": 1, "H": 1, "O": 1}),
    ("-C2H5", "[CH2][CH3]", {"C": 2, "H": 5}),
    ("-OCH3", "[OX2][CH3]", {"C": 1, "H": 3, "O": 1}),
    ("-Cl", "[Cl]", {"Cl": 1}),
    ("-COCH3", "[CX3](=O)[CH3]", {"C": 2, "H": 3, "O": 1}),
    ("-OC2H5", "[OX2][CH2][CH3]", {"C": 2, "H": 5, "O": 1}),
    ("-NO2", "[$([NX3](=O)=O),$([NX3+](=O)[O-])]", {"N": 1, "O": 2}),
    ("-C4H9", "[CX4]([CH3])([CH3])[CH3]", {"C": 4, "H": 9}),
    ("-CO2Me", "[CX3](=O)O[CH3]", {"C": 2, "H": 3, "O": 2}),
    ("-CF3", "[CX4](F)(F)F", {"C": 1, "F": 3}),
    ("-Br", "[Br]", {"Br": 1}),
    ("-OTMS", "[OX2][Si]([CH3])([CH3])[CH3]", {"C": 3, "H": 9, "O": 1, "Si": 1}),
    ("-TMSOH", "[OX2][Si]([CH3])([CH3])[CH3]", {"C": 3, "H": 10, "O": 1, "Si": 1}),
    ("-CH2Ph", "[CH2]c1ccccc1", {"C": 7, "H": 7}),
    ("-I", "[I]", {"I": 1}),
)
EI_CATIONS = (
    ("CH3CO+ (acylium)", "[CX3](=O)[CH3]", {"C": 2, "H": 3, "O": 1}),
    ("CF3+", "[CX4](F)(F)F", {"C": 1, "F": 3}),
    ("TMS+", "[Si]([CH3])([CH3])[CH3]", {"C": 3, "H": 9, "Si": 1}),
    ("C6H5+ (phenyl)", "c1ccccc1", {"C": 6, "H": 5}),
    ("C7H7+ (tropylium)", "[CH2]c1ccccc1", {"C": 7, "H": 7}),
    ("C6H5CO+ (benzoyl)", "c1ccccc1C(=O)", {"C": 7, "H": 5, "O": 1}),
)
ELECTRON = 0.000549
# Nominal offset -> abundance for each element; the offset is counted from the isotope RDKit's exact mass uses.
ISOTOPES = {
    "H": {0: .999885, 1: .000115}, "D": {0: 1.}, "T": {0: 1.}, "C": {0: .9893, 1: .0107}, "N": {0: .99636, 1: .00364},
    "O": {0: .99757, 1: .00038, 2: .00205}, "F": {0: 1.}, "Na": {0: 1.}, "P": {0: 1.}, "I": {0: 1.},
    "S": {0: .9499, 1: .0075, 2: .0425, 4: .0001}, "Cl": {0: .7576, 2: .2424}, "Br": {0: .5069, 2: .4931},
    "K": {0: .932581, 1: .000117, 2: .067302}, "Si": {0: .92223, 1: .04685, 2: .03092}, "B": {-1: .199, 0: .801},
}
ISOTOPE_DA = 1.00336       # 13C - 12C
CARBON_13_MOST = 2 * .011 / 12   # a 13C peak's height over its lighter ion's, per unit of m/z, at most (``carbon_isotope_peak``)


def carbon_isotope_peak(mz, height, lighter_mz, lighter_height, tolerance_da=.3) -> bool:
    """Whether an ion can be the 13C peak of a lighter ion: 1.003 above it and no taller than carbon allows. Each carbon
    adds 1.1 % of the lighter ion's height and an ion holds at most m/z / 12 carbons; twice that is allowed, for the
    scatter of measured heights and the heavier isotopes of other elements (29Si, 33S, 15N). An ion of m/z 122 so has a
    13C peak of at most 22 %: one of 60 % there is another compound (an acid beside its amide, an alcohol beside its
    amine)."""
    return abs(mz - lighter_mz - ISOTOPE_DA) <= tolerance_da and height <= CARBON_13_MOST * lighter_mz * lighter_height


HALOGENS = {"one Cl": {"Cl": 1}, "two Cl": {"Cl": 2}, "one Br": {"Br": 1}, "Br and Cl": {"Br": 1, "Cl": 1}, "two Br": {"Br": 2}}


def polarity_setting(settings):
    """The ion polarity a project's masses were recorded in: "+" (the default), "-", or None for both."""
    value = settings.get("ms_polarity", "+")
    return None if value == "both" else value


def _mass(composition):
    return sum(MASS[element] * count for element, count in composition.items())


def _combined(*parts, sign=1):
    """Element counts added together (or the later ones taken away, ``sign=-1``), keeping elements that reach zero out."""
    total = Counter(parts[0])
    for part in parts[1:]:
        for element, count in part.items():
            total[element] += sign * count
    return Counter({element: count for element, count in total.items() if count})


@lru_cache(maxsize=4096)
def _molecule(smiles):
    from rdkit import Chem
    from rdkit.Chem.Descriptors import ExactMolWt
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula

    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    composition = Counter()
    for element, count in re.findall(r"([A-Z][a-z]?)(\d*)", CalcMolFormula(mol)):
        composition[element] += int(count or 1)
    return mol, float(ExactMolWt(mol)), composition


NEUTRAL = "M (neutral mass)"
DRAWN = re.compile(r"^M\d?[+-]$")   # the label of a species seen as it is drawn: a cation, an anion, an ion of a salt


def family(smiles, polarity=None, neutral=False, ionization=None):
    """Every ion this structure can give: dicts of ``ion`` (label), ``mz``, ``charge``, ``polarity`` and ``composition``.

    ``polarity`` "+" or "-" keeps the ions of that mode; None keeps both. ``ionization`` "EI" gives the 70 eV
    electron-ionization molecular radical cation ``M+`` and diagnostic EI fragments; default (None / "ESI") gives
    electrospray adducts and in-source fragments. ``neutral`` adds the uncharged molecule's own mass (``ion`` =
    ``NEUTRAL``, ``polarity`` None): for typed masses only; a run records ions.
    """
    base = _ei_family(smiles) if str(ionization or "").upper() == "EI" else _family(smiles)
    ions = [ion for ion in base if polarity in (None, ion["polarity"])]
    found = _molecule(smiles) if neutral else None
    if found and not any(DRAWN.match(ion["ion"]) for ion in base):
        ions.append({"ion": NEUTRAL, "mz": found[1], "charge": 1, "polarity": None, "composition": found[2]})
    return ions


@lru_cache(maxsize=4096)
def _ei_family(smiles):
    """70 eV EI molecular radical cation (M+) and diagnostic EI fragment ions."""
    from rdkit import Chem

    found = _molecule(smiles)
    if found is None:
        return ()
    mol, mass, composition = found
    net = Chem.GetFormalCharge(mol)
    if net:
        return (_drawn(mass, composition, net),)
    ions = [{"ion": "M+", "mz": mass - ELECTRON, "charge": 1, "polarity": "+", "composition": Counter(composition)}]
    for label, smarts, lost in EI_LOSSES:
        patt = Chem.MolFromSmarts(smarts)
        if patt is not None and mol.HasSubstructMatch(patt):
            rem = _combined(composition, lost, sign=-1)
            frag_mz = mass - _mass(lost) - ELECTRON
            if frag_mz >= 25.0 and all(v >= 0 for v in rem.values()):
                ions.append({"ion": f"[M{label}]+", "mz": frag_mz, "charge": 1, "polarity": "+", "composition": rem})
    for label, smarts, cation in EI_CATIONS:
        patt = Chem.MolFromSmarts(smarts)
        if patt is not None and mol.HasSubstructMatch(patt):
            ions.append({"ion": label, "mz": _mass(cation) - ELECTRON, "charge": 1, "polarity": "+", "composition": Counter(cation)})
    return tuple(ions)


@lru_cache(maxsize=4096)
def _family(smiles):
    """`family` for both modes, worked out once per structure: a run's peaks ask for it thousands of times."""
    from rdkit import Chem

    found = _molecule(smiles)
    if found is None:
        return ()
    mol, mass, composition = found
    net = Chem.GetFormalCharge(mol)
    if net:   # drawn as an ion: it is seen as itself, in its own mode, with no adduct (RDKit's mass already counts the electrons)
        return (_drawn(mass, composition, net),)
    parts = Chem.GetMolFrags(mol, asMols=True)
    if any(Chem.GetFormalCharge(part) for part in parts):
        return _salt(mass, composition, parts)
    ions = []
    for label, molecules, charge, sign, change, shift in ADDUCTS:
        if charge == 2 and (mass < 300 or composition["N"] < 2):   # two charges need size and two basic sites
            continue
        ions.append({"ion": label, "mz": (molecules * mass + shift) / charge, "charge": charge, "polarity": sign,
                     "composition": _combined({element: count * molecules for element, count in composition.items()}, change)})
    # in-source fragments (``fragment``): each loss from [M+H]+ or [M-H]-, by its ion's mode, and each group's cation
    for label, smarts, lost in LOSSES:
        sign = label[-1]
        if label not in {ion["ion"] for ion in ions} and mol.HasSubstructMatch(Chem.MolFromSmarts(smarts)):
            charged = _combined(composition, {"H": 1 if sign == "+" else -1})
            ions.append({"ion": label, "mz": mass + (PROTON if sign == "+" else -PROTON) - _mass(lost), "charge": 1, "polarity": sign,
                         "composition": _combined(charged, lost, sign=-1), "fragment": True})
    for label, smarts, cation in CATIONS:
        if mol.HasSubstructMatch(Chem.MolFromSmarts(smarts)):
            ions.append({"ion": label, "mz": _mass(cation) - ELECTRON, "charge": 1, "polarity": "+", "composition": Counter(cation),
                         "fragment": True})
    return tuple(ions)


def group_losses(structures):
    """The neutrals (formulas, "C4H8") the groups of the listed structures lose in the source (``LOSSES``), for
    ``lcms.components``: a protecting group's loss is named only where a structure of the flask has the group."""
    return {ion["ion"][5:-2] for smiles in structures if smiles for ion in _family(smiles) if ion.get("fragment") and ion["ion"].startswith("[M")}


def _drawn(mass, composition, net):
    """A species that carries a net charge as it is drawn, seen as itself: ``M+``, ``M2+`` or ``M-`` at its own mass."""
    sign = "+" if net > 0 else "-"
    return {"ion": f"M{abs(net) if abs(net) > 1 else ''}{sign}", "mz": mass / abs(net), "charge": abs(net),
            "polarity": sign, "composition": composition}


def _salt(mass, composition, parts):
    """The ions of a salt drawn with its counter-ion (no net charge, charged pieces): each charged piece of more than
    one atom as itself, and, of a salt of three or more pieces, what is left when one singly charged piece leaves
    (a metal complex drawn as a metal ion beside its ligands, less its PF6-). The uncharged salt's adducts do not
    apply: electrospray sees the ions. A carbanion is a ligand of the metal drawn beside it, not an ion of its own."""
    from rdkit import Chem

    ions = {}
    for part in parts:
        charge = Chem.GetFormalCharge(part)
        if not charge or any(atom.GetSymbol() == "C" and atom.GetFormalCharge() < 0 for atom in part.GetAtoms()):
            continue
        _, own_mass, own = _molecule(Chem.MolToSmiles(part))
        found = [_drawn(own_mass, own, charge)] if part.GetNumAtoms() > 1 else []
        if abs(charge) == 1 and len(parts) > 2:
            found.append(_drawn(mass - own_mass, _combined(composition, own, sign=-1), -charge))
        ions.update({(ion["ion"], round(ion["mz"], 4)): ion for ion in found})
    return tuple(ions.values())


def elements(structures):
    """The elements of a flask, from the SMILES of everything in it (the scheme's compounds, reagents, catalyst,
    solvents and counter-ions, and the solvent the sample was made up in), for ``lcms.components``: an isotope pattern
    is named only for an element the flask holds. A SMILES that cannot be read adds nothing."""
    return {element for smiles in structures for found in [_molecule(smiles)] if found for element in found[2]}


def preformed(structures):
    """(m/z, label) of every ion the listed structures are drawn as (a cation, an anion, the ions of a salt), for
    ``lcms.components``: a component whose tallest ion is one of them is read as that ion, not as its [M+H]+."""
    return sorted({(round(ion["mz"], 4), ion["ion"]) for smiles in structures for ion in _family(smiles) if DRAWN.match(ion["ion"])})


def matches(smiles, observed_mz, *, tolerance_da=.3, polarity=None, neutral=False, ionization=None):
    """Observed m/z values that fit an ion of this structure: dicts of ``mz``, ``adduct`` (the ion), ``error_da`` and the ion.

    ``neutral``: the values were typed, so each is also tried as the molecule's own mass (``family``).
    """
    return [{"mz": float(mz), "adduct": ion["ion"], "error_da": float(mz - ion["mz"]), "charge": ion["charge"],
             "composition": ion["composition"]}
            for mz in observed_mz for ion in family(smiles, polarity, neutral, ionization=ionization) if abs(mz - ion["mz"]) <= tolerance_da]


def pattern(composition):
    """Abundance of the M+2 and M+4 peaks relative to the monoisotopic peak, or None for an element not tabulated."""
    if any(count < 0 or element not in ISOTOPES for element, count in composition.items() if count):
        return None
    total = {0: 1.}
    for element, count in composition.items():
        for _ in range(count):
            step = {}
            for offset, weight in total.items():
                for shift, share in ISOTOPES[element].items():
                    if -2 <= offset + shift <= 6:
                        step[offset + shift] = step.get(offset + shift, 0.) + weight * share
            total = step
    return [total.get(2, 0.) / total[0], total.get(4, 0.) / total[0]]


def observed_pattern(spectrum, mz, charge=1, tolerance_da=.3):
    """(M+2, M+4) heights relative to the ion's, read from a peak's spectrum of [m/z, intensity] pairs."""
    def height(where):
        return max((value for at, value in spectrum if abs(at - where) <= tolerance_da), default=0.)

    top = height(mz)
    return None if top <= 0 else [height(mz + 2 / charge) / top, height(mz + 4 / charge) / top]


def agrees(expected, observed):
    """Whether observed M+2 and M+4 heights fit the expected pattern: within 0.15 plus a fifth of the expected value."""
    return all(abs(seen - wanted) <= .15 + .2 * wanted for wanted, seen in zip(expected, observed))


def isotope_check(composition, spectrum, mz, charge=1, tolerance_da=.3):
    """Expected and observed M+2/M+4 for one matched ion, when either is large enough to say something; else None."""
    expected = pattern(composition)
    observed = observed_pattern(spectrum, mz, charge, tolerance_da) if spectrum else None
    if expected is None or observed is None or max(expected[0], observed[0]) < .2:
        return None
    return {"expected": expected, "observed": observed, "agrees": agrees(expected, observed)}


def halogen_hint(spectrum, mz, tolerance_da=.3):
    """The Cl/Br content an unexplained ion's M+2 and M+4 peaks suggest, or None."""
    observed = observed_pattern(spectrum, mz, 1, tolerance_da) if spectrum else None
    if observed is None or observed[0] < .2:
        return None
    fits = [(sum(abs(a - b) for a, b in zip(pattern(composition), observed)), name)
            for name, composition in HALOGENS.items() if agrees(pattern(composition), observed)]
    return min(fits)[1] if fits else None
