"""Find a compound by its name, abbreviation or CAS number and put it into a drawing dialog, without drawing it.

The names come from what the app ships, on this computer only: the table of solvents and common residues
(``common_impurities``), the internal standards, and the table of common compounds
(``data/named_compounds.zip``: Wikidata and EPA DSSTox, both CC0, cut to the
compounds of the app's patent reagent table and the well-known ones). ``SHORTHAND`` adds,
by hand, the abbreviations chemists type (HATU, LDA, Boc2O), each pointing at a CAS number of that table and
carrying no structure of its own. Nothing is looked up on the network.

Typing is matched without regard to case, spaces, hyphens, commas or subscripts: "t-buoh", "tBuOH" and "TBUOH" find
tert-butyl alcohol. Digits alone are read as a CAS registry number, with or without its hyphens; its check digit is
tested first, so a mistyped number is called not valid and not merely unknown.

Every compound is one entry, ``{"name", "smiles", "kind", "names", "cas", "keys", "common"}``. ``common`` says how
common a compound is (patent reactions that used it, or a tenth of its Wikipedia articles) and orders matches of
the same kind. The table is read once, on a thread of its own as soon as a search field is made, and a sorted index
of every name (``_index``) finds the names that begin with what is typed without reading them all.

``NameSearch`` suggests while the chemist types: a dropdown of the three best matches under the field, each with
its drawing, its name and what matched. Arrow keys and Enter pick one, Tab takes the first, Escape closes it.
"""
from __future__ import annotations

import json
import re
import threading
import unicodedata
import zipfile
from bisect import bisect_left
from functools import lru_cache
from importlib.resources import files

import shiboken6
from PySide6.QtCore import QEvent, QPoint, Qt, QTimer, Signal
from PySide6.QtGui import QCursor
from PySide6.QtWidgets import QFrame, QHBoxLayout, QLabel, QLineEdit, QMenu, QVBoxLayout, QWidget

from ..theme import BOND_SMALL, COLORS, Elided, set_role
from .structure_bank import MoleculeView

# The shorthand chemists type, written by hand: (CAS number, the compound meant, abbreviations). Each
# CAS number was checked against the built table before it went in. Left out because a
# chemist may mean another compound: DMA (also dimethylaniline), TCE (also trichloroethylene), EA. Left out because
# neither source gives a structure RDKit reads: Pd(dppf)Cl2.
SHORTHAND = [
    # solvents
    ("75-09-2", "dichloromethane", ("DCM", "CH2Cl2", "methylene chloride")),
    ("109-99-9", "tetrahydrofuran", ("THF",)),
    ("68-12-2", "N,N-dimethylformamide", ("DMF",)),
    ("67-68-5", "dimethyl sulfoxide", ("DMSO",)),
    ("75-05-8", "acetonitrile", ("MeCN", "ACN", "CH3CN")),
    ("141-78-6", "ethyl acetate", ("EtOAc", "AcOEt")),
    ("60-29-7", "diethyl ether", ("Et2O", "ether")),
    ("67-56-1", "methanol", ("MeOH",)),
    ("64-17-5", "ethanol", ("EtOH",)),
    ("67-63-0", "2-propanol", ("IPA", "iPrOH", "isopropanol")),
    ("75-65-0", "tert-butanol", ("tBuOH", "t-BuOH")),
    ("107-06-2", "1,2-dichloroethane", ("DCE",)),
    ("110-71-4", "1,2-dimethoxyethane", ("DME", "glyme")),
    ("872-50-4", "N-methyl-2-pyrrolidone", ("NMP",)),
    ("127-19-5", "N,N-dimethylacetamide", ("DMA", "DMAc")),
    ("680-31-9", "hexamethylphosphoramide", ("HMPA",)),
    ("7226-23-5", "DMPU", ("DMPU",)),
    ("1634-04-4", "methyl tert-butyl ether", ("MTBE",)),
    ("96-47-9", "2-methyltetrahydrofuran", ("2-MeTHF", "MeTHF")),
    ("5614-37-9", "cyclopentyl methyl ether", ("CPME",)),
    ("108-88-3", "toluene", ("PhMe",)),
    ("71-43-2", "benzene", ("PhH",)),
    ("67-66-3", "chloroform", ("CHCl3",)),
    ("56-23-5", "carbon tetrachloride", ("CCl4",)),
    ("64-19-7", "acetic acid", ("AcOH", "HOAc")),
    ("76-05-1", "trifluoroacetic acid", ("TFA",)),
    ("75-89-8", "2,2,2-trifluoroethanol", ("TFE",)),
    ("920-66-1", "hexafluoroisopropanol", ("HFIP",)),
    ("110-86-1", "pyridine", ("py", "pyr")),
    ("75-52-5", "nitromethane", ("MeNO2",)),
    # bases
    ("121-44-8", "triethylamine", ("TEA", "Et3N", "NEt3")),
    ("7087-68-5", "N,N-diisopropylethylamine", ("DIPEA", "DIEA", "iPr2NEt", "Hunig's base")),
    ("6674-22-2", "1,8-diazabicyclo[5.4.0]undec-7-ene", ("DBU",)),
    ("3001-72-7", "1,5-diazabicyclo[4.3.0]non-5-ene", ("DBN",)),
    ("280-57-9", "1,4-diazabicyclo[2.2.2]octane", ("DABCO",)),
    ("1122-58-3", "4-dimethylaminopyridine", ("DMAP",)),
    ("109-02-4", "N-methylmorpholine", ("NMM",)),
    ("108-48-5", "2,6-lutidine", ("lutidine",)),
    ("108-75-8", "2,4,6-collidine", ("collidine",)),
    ("80-70-6", "1,1,3,3-tetramethylguanidine", ("TMG",)),
    ("4111-54-0", "lithium diisopropylamide", ("LDA",)),
    ("4039-32-1", "lithium bis(trimethylsilyl)amide", ("LiHMDS", "LHMDS")),
    ("1070-89-9", "sodium bis(trimethylsilyl)amide", ("NaHMDS",)),
    ("40949-94-8", "potassium bis(trimethylsilyl)amide", ("KHMDS",)),
    ("109-72-8", "n-butyllithium", ("n-BuLi", "BuLi", "nBuLi")),
    ("598-30-1", "sec-butyllithium", ("s-BuLi", "sBuLi")),
    ("594-19-4", "tert-butyllithium", ("t-BuLi", "tBuLi")),
    ("917-54-4", "methyllithium", ("MeLi",)),
    ("7646-69-7", "sodium hydride", ("NaH",)),
    ("7693-26-7", "potassium hydride", ("KH",)),
    ("865-47-4", "potassium tert-butoxide", ("KOtBu", "tBuOK", "t-BuOK")),
    ("865-48-5", "sodium tert-butoxide", ("NaOtBu", "tBuONa")),
    ("124-41-4", "sodium methoxide", ("NaOMe", "MeONa")),
    ("141-52-6", "sodium ethoxide", ("NaOEt", "EtONa")),
    ("584-08-7", "potassium carbonate", ("K2CO3",)),
    ("534-17-8", "caesium carbonate", ("Cs2CO3",)),
    ("497-19-8", "sodium carbonate", ("Na2CO3",)),
    ("144-55-8", "sodium bicarbonate", ("NaHCO3",)),
    ("1310-58-3", "potassium hydroxide", ("KOH",)),
    ("1310-73-2", "sodium hydroxide", ("NaOH",)),
    ("1310-65-2", "lithium hydroxide", ("LiOH",)),
    ("7778-53-2", "tripotassium phosphate", ("K3PO4",)),
    ("13400-13-0", "caesium fluoride", ("CsF",)),
    ("7789-23-3", "potassium fluoride", ("KF",)),
    # coupling and activating reagents
    ("148893-10-1", "HATU", ("HATU",)),
    ("94790-37-1", "HBTU", ("HBTU",)),
    ("125700-67-6", "TBTU", ("TBTU",)),
    ("128625-52-5", "PyBOP", ("PyBOP",)),
    ("1892-57-5", "1-ethyl-3-(3-dimethylaminopropyl)carbodiimide", ("EDC", "EDCI", "WSC")),
    ("25952-53-8", "EDC hydrochloride", ("EDC·HCl", "EDC.HCl", "EDCI·HCl", "EDCI.HCl")),
    ("538-75-0", "N,N'-dicyclohexylcarbodiimide", ("DCC",)),
    ("693-13-0", "N,N'-diisopropylcarbodiimide", ("DIC",)),
    ("2592-95-2", "1-hydroxybenzotriazole", ("HOBt",)),
    ("39968-33-7", "1-hydroxy-7-azabenzotriazole", ("HOAt",)),
    ("530-62-1", "1,1'-carbonyldiimidazole", ("CDI",)),
    ("68957-94-8", "propylphosphonic anhydride", ("T3P",)),
    ("3849-21-6", "ethyl cyano(hydroxyimino)acetate", ("Oxyma",)),
    ("6066-82-6", "N-hydroxysuccinimide", ("NHS", "HOSu")),
    ("26386-88-9", "diphenylphosphoryl azide", ("DPPA",)),
    ("2446-83-5", "diisopropyl azodicarboxylate", ("DIAD",)),
    ("1972-28-7", "diethyl azodicarboxylate", ("DEAD",)),
    # protecting-group and sulfonyl reagents
    ("24424-99-5", "di-tert-butyl dicarbonate", ("Boc2O", "Boc anhydride")),
    ("501-53-1", "benzyl chloroformate", ("CbzCl", "Cbz-Cl", "ZCl")),
    ("28920-43-6", "Fmoc chloride", ("FmocCl", "Fmoc-Cl")),
    ("82911-69-1", "Fmoc N-hydroxysuccinimide ester", ("Fmoc-OSu", "FmocOSu")),
    ("18162-48-6", "tert-butyldimethylsilyl chloride", ("TBSCl", "TBDMSCl", "TBS-Cl")),
    ("69739-34-0", "tert-butyldimethylsilyl triflate", ("TBSOTf", "TBDMSOTf")),
    ("13154-24-0", "triisopropylsilyl chloride", ("TIPSCl",)),
    ("80522-42-5", "triisopropylsilyl triflate", ("TIPSOTf",)),
    ("58479-61-1", "tert-butyldiphenylsilyl chloride", ("TBDPSCl",)),
    ("75-77-4", "chlorotrimethylsilane", ("TMSCl",)),
    ("27607-77-8", "trimethylsilyl triflate", ("TMSOTf",)),
    ("994-30-9", "chlorotriethylsilane", ("TESCl",)),
    ("107-30-2", "chloromethyl methyl ether", ("MOMCl",)),
    ("76513-69-4", "2-(trimethylsilyl)ethoxymethyl chloride", ("SEMCl",)),
    ("100-39-0", "benzyl bromide", ("BnBr",)),
    ("100-44-7", "benzyl chloride", ("BnCl",)),
    ("824-94-2", "4-methoxybenzyl chloride", ("PMBCl",)),
    ("110-87-2", "3,4-dihydro-2H-pyran", ("DHP",)),
    ("108-24-7", "acetic anhydride", ("Ac2O",)),
    ("75-36-5", "acetyl chloride", ("AcCl",)),
    ("98-88-4", "benzoyl chloride", ("BzCl",)),
    ("3282-30-2", "pivaloyl chloride", ("PivCl",)),
    ("76-83-5", "trityl chloride", ("TrCl", "TrtCl")),
    ("98-59-9", "4-toluenesulfonyl chloride", ("TsCl", "tosyl chloride")),
    ("124-63-0", "methanesulfonyl chloride", ("MsCl", "mesyl chloride")),
    ("358-23-6", "trifluoromethanesulfonic anhydride", ("Tf2O", "triflic anhydride")),
    ("37595-74-7", "N-phenyl-bis(trifluoromethanesulfonimide)", ("PhNTf2",)),
    ("429-41-4", "tetrabutylammonium fluoride", ("TBAF",)),
    ("311-28-4", "tetrabutylammonium iodide", ("TBAI",)),
    ("1643-19-2", "tetrabutylammonium bromide", ("TBAB",)),
    # oxidants
    ("937-14-4", "3-chloroperoxybenzoic acid", ("mCPBA", "m-CPBA", "MCPBA")),
    ("87413-09-0", "Dess-Martin periodinane", ("DMP", "Dess-Martin")),
    ("61717-82-6", "2-iodoxybenzoic acid", ("IBX",)),
    ("26299-14-9", "pyridinium chlorochromate", ("PCC",)),
    ("20039-37-6", "pyridinium dichromate", ("PDC",)),
    ("2564-83-2", "TEMPO", ("TEMPO",)),
    ("7529-22-8", "N-methylmorpholine N-oxide", ("NMO",)),
    ("114615-82-6", "tetrapropylammonium perruthenate", ("TPAP",)),
    ("84-58-2", "2,3-dichloro-5,6-dicyano-1,4-benzoquinone", ("DDQ",)),
    ("16774-21-3", "ceric ammonium nitrate", ("CAN",)),
    ("20816-12-0", "osmium tetroxide", ("OsO4",)),
    ("7722-64-7", "potassium permanganate", ("KMnO4",)),
    ("7790-28-5", "sodium periodate", ("NaIO4",)),
    ("7722-84-1", "hydrogen peroxide", ("H2O2",)),
    ("75-91-2", "tert-butyl hydroperoxide", ("TBHP",)),
    ("7681-52-9", "sodium hypochlorite", ("NaOCl", "bleach")),
    ("1313-13-9", "manganese dioxide", ("MnO2",)),
    ("3240-34-4", "(diacetoxyiodo)benzene", ("PIDA", "BAIB", "PhI(OAc)2")),
    ("2712-78-9", "[bis(trifluoroacetoxy)iodo]benzene", ("PIFA",)),
    ("79-37-8", "oxalyl chloride", ("(COCl)2",)),
    ("75-18-3", "dimethyl sulfide", ("DMS", "Me2S")),
    # reductants and hydrides
    ("16940-66-2", "sodium borohydride", ("NaBH4",)),
    ("16853-85-3", "lithium aluminium hydride", ("LiAlH4", "LAH")),
    ("1191-15-7", "diisobutylaluminium hydride", ("DIBAL", "DIBAL-H", "DIBALH")),
    ("25895-60-7", "sodium cyanoborohydride", ("NaBH3CN", "NaCNBH3")),
    ("56553-60-7", "sodium triacetoxyborohydride", ("NaBH(OAc)3", "STAB")),
    ("16949-15-8", "lithium borohydride", ("LiBH4",)),
    ("14044-65-6", "borane tetrahydrofuran complex", ("BH3·THF", "BH3.THF")),
    ("13292-87-0", "borane dimethyl sulfide complex", ("BH3·SMe2", "BH3.SMe2", "BMS")),
    ("280-64-8", "9-borabicyclo[3.3.1]nonane", ("9-BBN",)),
    ("617-86-7", "triethylsilane", ("Et3SiH",)),
    ("688-73-3", "tributyltin hydride", ("Bu3SnH",)),
    # catalysts and ligands
    ("14221-01-3", "tetrakis(triphenylphosphine)palladium(0)", ("Pd(PPh3)4",)),
    ("3375-31-3", "palladium(II) acetate", ("Pd(OAc)2",)),
    ("13965-03-2", "bis(triphenylphosphine)palladium(II) dichloride", ("PdCl2(PPh3)2", "Pd(PPh3)2Cl2")),
    ("51364-51-3", "tris(dibenzylideneacetone)dipalladium(0)", ("Pd2(dba)3",)),
    ("603-35-0", "triphenylphosphine", ("PPh3", "TPP")),
    ("564483-18-7", "XPhos", ("XPhos",)),
    ("657408-07-6", "SPhos", ("SPhos",)),
    ("1070663-78-3", "BrettPhos", ("BrettPhos",)),
    ("787618-22-8", "RuPhos", ("RuPhos",)),
    ("564483-19-8", "tBuXPhos", ("tBuXPhos", "t-BuXPhos")),
    ("857356-94-6", "Me4tBuXPhos", ("Me4tBuXPhos", "tetramethyl-tBuXPhos")),
    ("213697-53-1", "DavePhos", ("DavePhos",)),
    ("224311-51-7", "JohnPhos", ("JohnPhos",)),
    ("1028206-56-5", "XPhos Pd G1", ("XPhos Pd G1", "XPhos palladacycle")),
    ("98327-87-8", "BINAP", ("BINAP",)),
    ("12150-46-8", "1,1'-bis(diphenylphosphino)ferrocene", ("dppf",)),
    ("1663-45-2", "1,2-bis(diphenylphosphino)ethane", ("dppe",)),
    ("7681-65-4", "copper(I) iodide", ("CuI",)),
    ("246047-72-3", "Grubbs catalyst, second generation", ("Grubbs II", "G-II")),
    ("301224-40-8", "Hoveyda-Grubbs catalyst, second generation", ("Hoveyda-Grubbs II", "HG-II")),
    ("78-67-1", "azobisisobutyronitrile", ("AIBN",)),
    ("94-36-0", "benzoyl peroxide", ("BPO",)),
    # halogenating and other reagents
    ("128-08-5", "N-bromosuccinimide", ("NBS",)),
    ("128-09-6", "N-chlorosuccinimide", ("NCS",)),
    ("516-12-1", "N-iodosuccinimide", ("NIS",)),
    ("140681-55-6", "Selectfluor", ("Selectfluor",)),
    ("38078-09-0", "diethylaminosulfur trifluoride", ("DAST",)),
    ("19172-47-5", "Lawesson's reagent", ("Lawesson's", "LR")),
    ("29684-56-8", "Burgess reagent", ("Burgess",)),
    ("104-15-4", "p-toluenesulfonic acid", ("TsOH", "p-TsOH", "PTSA", "pTSA")),
    ("6192-52-5", "p-toluenesulfonic acid monohydrate", ("TsOH·H2O", "TsOH.H2O")),
    ("24057-28-1", "pyridinium p-toluenesulfonate", ("PPTS",)),
    ("5872-08-2", "camphorsulfonic acid", ("CSA",)),
    ("1493-13-6", "trifluoromethanesulfonic acid", ("TfOH", "triflic acid")),
    ("75-75-2", "methanesulfonic acid", ("MsOH",)),
    ("109-63-7", "boron trifluoride diethyl etherate", ("BF3·OEt2", "BF3.OEt2", "BF3 etherate")),
    ("7550-45-0", "titanium tetrachloride", ("TiCl4",)),
    ("546-68-9", "titanium(IV) isopropoxide", ("Ti(OiPr)4",)),
    ("7446-70-0", "aluminium chloride", ("AlCl3",)),
    ("7646-85-7", "zinc chloride", ("ZnCl2",)),
    ("7677-24-9", "trimethylsilyl cyanide", ("TMSCN",)),
    ("4648-54-8", "trimethylsilyl azide", ("TMSN3",)),
    ("26628-22-8", "sodium azide", ("NaN3",)),
    ("18107-18-1", "(trimethylsilyl)diazomethane", ("TMSCHN2", "TMS-diazomethane")),
    ("10025-87-3", "phosphoryl chloride", ("POCl3",)),
    ("7719-09-7", "thionyl chloride", ("SOCl2",)),
    ("73183-34-3", "bis(pinacolato)diboron", ("B2pin2", "B2Pin2")),
    ("25015-63-8", "pinacolborane", ("HBpin",)),
    ("98-80-6", "phenylboronic acid", ("PhB(OH)2",)),
    ("12125-02-9", "ammonium chloride", ("NH4Cl",)),
    ("7757-82-6", "sodium sulfate", ("Na2SO4",)),
    ("7487-88-9", "magnesium sulfate", ("MgSO4",)),
    ("7772-98-7", "sodium thiosulfate", ("Na2S2O3",)),
    ("7647-01-0", "hydrogen chloride", ("HCl",)),
    ("7664-93-9", "sulfuric acid", ("H2SO4",)),
    # from the alias list the app had before this table: residues and internal standards
    ("17455-13-9", "18-crown-6", ("18C6", "18-c-6")),
    ("128-37-0", "butylated hydroxytoluene", ("BHT",)),
    ("67-64-1", "acetone", ("Me2CO",)),
    ("100-52-7", "benzaldehyde", ("PhCHO",)),
    ("78-93-3", "butan-2-one", ("MEK",)),
    ("107-46-0", "hexamethyldisiloxane", ("HMDSO",)),
    ("110-54-3", "hexane", ("hexanes",)),
    ("7732-18-5", "water", ("H2O",)),
    ("621-23-8", "1,3,5-trimethoxybenzene", ("TMB",)),
    ("67-71-0", "dimethyl sulfone", ("DMSO2", "MSM")),
    ("74-95-3", "dibromomethane", ("CH2Br2",)),
    ("87-85-4", "hexamethylbenzene", ("HMB",)),
]
# The roles a compound picked for a scheme can have, as the scheme's text takes them and as the menu says them. A
# solvent stands over the arrow like a reagent; the scheme's reader tells the two apart by structure.
SCHEME_ROLES = (("reactant", "Starting material"), ("reagent", "Reagent or solvent"), ("product", "Product"))
PAUSE_MS = 150   # the dropdown follows the typing once it pauses this long (following every key, typing lagged)
SHOWN = 3   # matches the dropdown shows
MOST = 10   # matches it shows after "more"


# Greek letters as chemists also type them: without this "β-picoline" was compared as "picoline" and found
# α-picoline first.
GREEK = str.maketrans({"α": "alpha", "β": "beta", "γ": "gamma", "δ": "delta", "ε": "epsilon", "ζ": "zeta", "η": "eta",
                       "θ": "theta", "κ": "kappa", "λ": "lambda", "μ": "mu", "ξ": "xi", "π": "pi", "σ": "sigma", "τ": "tau",
                       "φ": "phi", "χ": "chi", "ψ": "psi", "ω": "omega"})


def _key(text: str) -> str:
    """Text as it is compared: lower case, subscripts as digits, Greek letters spelled out, letters and digits only."""
    return re.sub(r"[^a-z0-9]", "", unicodedata.normalize("NFKC", text).lower().translate(GREEK))


def _written(text: str) -> str:
    """Text as it is written, but for case and the spaces around it: what an exact match of a name compares."""
    return unicodedata.normalize("NFKC", text).strip().casefold()


def _bare(key: str) -> str:
    """A name's key without its leading locants: "135trimethoxybenzene" -> "trimethoxybenzene"."""
    return re.sub(r"^\d+(?=[a-z])", "", key)


def cas_number(text: str) -> str | None:
    """A typed CAS registry number as it is written, "75-09-2"; "" when the text is a number of that form whose
    check digit does not fit (a typing mistake); None when the text is not a CAS number at all.

    The last digit of a CAS number is a check: the others, counted from the right, times 1, 2, 3 ..., summed, mod 10.
    """
    digits = re.sub(r"[\s\-\u2010-\u2015]", "", unicodedata.normalize("NFKC", text))
    if not digits.isdigit() or not 5 <= len(digits) <= 10:
        return None
    body = digits[:-1]
    fits = sum(place * int(digit) for place, digit in enumerate(reversed(body), 1)) % 10 == int(digits[-1])
    return f"{body[:-2]}-{body[-2:]}-{digits[-1]}" if fits else ""


def _entry(found: dict, name: str, smiles: str, kind: str, synonyms=(), cas=(), common: float = 0) -> None:
    """Put one compound of any table into the index ``found`` (canonical SMILES -> entry). A structure that is
    there already gains the new names and CAS numbers; a table without a structure for a name adds nothing.
    ``common`` is the table's measure of how common the compound is, larger for more common."""
    from rdkit import Chem
    molecule = Chem.MolFromSmiles(smiles) if smiles else None
    if molecule is None or not molecule.GetNumHeavyAtoms():   # a grease or an oil has no one structure
        return
    entry = found.setdefault(Chem.MolToSmiles(molecule), {"name": name, "smiles": smiles, "kind": kind, "names": [], "cas": [],
                                                           "common": 0})
    entry["common"] = max(entry["common"], common)
    for text in (name, *synonyms):
        if _key(text) and _key(text) not in map(_key, entry["names"]):
            entry["names"].append(text)
    entry["cas"] += [number for number in map(cas_number, cas) if number and number not in entry["cas"]]


def _packed() -> list:
    """The table of common compounds: [name, canonical SMILES, [names], [CAS numbers], common] each."""
    source = files("reactionnmr").joinpath("data/named_compounds.zip")
    if not source.is_file():
        return []
    with zipfile.ZipFile(source) as archive:
        return json.loads(archive.read("named_compounds.json"))["compounds"]


_loading = threading.Lock()


@lru_cache(maxsize=1)
def named_compounds() -> tuple[dict, ...]:
    """Every compound the app ships a name and a structure for, one entry per structure: ``names`` are its name,
    synonyms and abbreviations, ``cas`` its CAS numbers, ``keys`` the names as they are compared."""
    with _loading:   # the thread a search field starts and a first search do not read it twice
        return _named_compounds()


def _named_compounds() -> tuple[dict, ...]:
    from ... import common_impurities
    from ...reaction_candidates import INTERNAL_STANDARDS
    found = {}
    for item in common_impurities.library()["compounds"]:
        _entry(found, item["name"], item.get("smiles") or "", "solvent" if item["name"] in common_impurities.SOLVENTS else "common residue")
    for name, smiles in INTERNAL_STANDARDS:
        _entry(found, name, smiles, "internal standard")
    for name, canonical, names, numbers, common in _packed():   # canonical already: no structure is read here
        entry = found.get(canonical)
        if entry is None:
            entry = found[canonical] = {"name": name, "smiles": canonical, "kind": "common compound", "names": [], "cas": [],
                                        "common": 0}
        entry["common"] = max(entry["common"], common)
        held = set(map(_key, entry["names"]))
        for text in (name, *names):
            if _key(text) and _key(text) not in held:
                entry["names"].append(text)
                held.add(_key(text))
        entry["cas"] += [number for number in numbers if number not in entry["cas"]]
    by_cas = {number: entry for entry in found.values() for number in entry["cas"]}
    for number, _meant, abbreviations in SHORTHAND:
        entry = by_cas.get(number)
        if entry is not None:
            held = set(map(_key, entry["names"]))
            entry["names"] += [text for text in abbreviations if _key(text) not in held]
            entry["shorthand"] = entry.get("shorthand", ()) + tuple(map(_key, abbreviations))
    return tuple(dict(entry, keys=tuple(map(_key, entry["names"]))) for entry in found.values())


_made = {}   # the table the index was made from, and the index


def _index() -> tuple[list, list, list]:
    """Every name's key and every CAS number's digits, sorted, with the compound each belongs to: a prefix is found
    by bisection, whatever the size of the table. Made again only when the table is another one (a test's)."""
    compounds = named_compounds()
    if _made.get("of") is not compounds:
        names = sorted((key, place, slot) for place, compound in enumerate(compounds) for slot, key in enumerate(compound["keys"]) if key)
        numbers = sorted((number.replace("-", ""), place, number) for place, compound in enumerate(compounds) for number in compound["cas"])
        bare = sorted((_bare(key), place, slot) for key, place, slot in names if _bare(key) != key)
        _made.update(of=compounds, index=(names, [key for key, _, _ in names], numbers, bare, [key for key, _, _ in bare]))
    return _made["index"]


def preload() -> None:
    """Read the table and make the index on a thread of its own, so that the window never waits for it."""
    threading.Thread(target=_index, daemon=True).start()


def search(text: str, most: int = MOST) -> list[dict]:
    """The named compounds a typed text finds, best first:
    0. an abbreviation of the hand-written shorthand, whole ("TMB" is trimethoxybenzene here, not tetramethylbenzidine);
    1. the compound whose own name is the text as typed, but for case (first, so that an exact
       name never comes after other compounds);
    2. one with another name that is the text as typed;
    3. any other whole name once case, spaces and punctuation are set aside ("(-)-glycidol" for "glycidol"), or a
       whole CAS number;
    4. a name that is the text after its leading locants ("1,3,5-trimethoxybenzene" for "trimethoxybenzene");
    5. a compound whose own name starts with the text (so "di" shows dichloromethane before water's "dihydridooxygen");
    6. another of its names, or its CAS number, that starts with the text;
    7. a name that holds the text, from two characters on.
    Within each, the more common compound first. Digits are matched against CAS numbers, with or without hyphens.
    Each is the compound with ``"matched"``, the name or number that was found. Nothing is drawn here: a dropdown row
    draws its compound (``Match``), as drawing every match took most of a keystroke's time."""
    typed = _key(text)
    if not typed:
        return []
    written = _written(text)
    compounds = named_compounds()
    names, keys, numbers, bare, bare_keys = _index()
    best = {}   # compound -> (rank, length, what matched)

    def offer(place, rank, length, matched):
        if place not in best or (rank, length) < best[place][:2]:
            best[place] = (rank, length, matched)

    for key, place, slot in names[bisect_left(keys, typed):]:   # names that begin with the text
        if not key.startswith(typed):
            break
        compound, name = compounds[place], compounds[place]["names"][slot]
        if key == typed:
            rank = 0 if typed in compound.get("shorthand", ()) else (1 if slot == 0 else 2) if _written(name) == written else 3
        else:
            rank = 5 if slot == 0 else 6
        offer(place, rank, len(key), name)
    for key, place, slot in bare[bisect_left(bare_keys, typed) if len(typed) > 3 else len(bare):]:   # whole but for the leading
        if key != typed:                                                                       # locants, from four letters on
            break
        offer(place, 4, len(key), compounds[place]["names"][slot])
    # Names that hold it, only when the beginnings leave room, and not for digits alone: those are a CAS number, and
    # inside names they are code numbers ("0123" in pentagastrin's ICI-50123).
    if len(typed) > 1 and len(best) < most and not typed.isdigit():
        for key, place, slot in names:
            if typed in key and not key.startswith(typed):
                offer(place, 7, len(key), compounds[place]["names"][slot])
    raw = unicodedata.normalize("NFKC", text)
    if typed.isdigit() and not re.search(r"[^\d\s\-\u2010-\u2015]", raw):   # a CAS number, whole or as far as typed
        start = bisect_left(numbers, (typed,))
        for digits, place, number in numbers[start:]:
            if not digits.startswith(typed):
                break
            offer(place, 3 if digits == typed else 6, len(number), number)
    ranked = sorted(best.items(), key=lambda item: (item[1][0], -compounds[item[0]].get("common", 0), item[1][1], item[0]))
    return [dict(compounds[place], matched=matched) for place, (_, _, matched) in ranked[:most]]


@lru_cache(maxsize=256)
def molblock(smiles: str) -> str:
    from ...adapters.structures import normalize_structure
    return normalize_structure(smiles, "smiles").molblock


class Match(QFrame):
    """One compound a search found, as a row of the dropdown: its drawing, its name, and under the name what was
    matched (an abbreviation, a CAS number) or what kind of compound it is. A click picks it, after a menu of roles
    when the search is for a scheme."""

    chosen = Signal(dict, str)   # the compound and its role ("" when no roles are asked)

    def __init__(self, compound: dict, roles=(), parent=None):
        super().__init__(parent)
        self.compound, self.roles = dict(compound, molblock=molblock(compound["smiles"])), tuple(roles)
        set_role(self, "card", selected="false", suggested="false")
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setFixedHeight(52)   # one height for every row, so three of them are a steady block
        other = compound["matched"] if compound["matched"] != compound["name"] else ""
        self.setAccessibleName(f"Add {compound['name']}")
        self.setToolTip(f"{compound['name']} ({compound['kind']})" + (f", found as {other}" if other else "")
                        + (". Click to choose its place in the scheme." if roles else ". Click to add it."))
        layout = QHBoxLayout(self)
        layout.setContentsMargins(6, 3, 8, 3)
        layout.setSpacing(8)
        self.view = MoleculeView(self.compound["molblock"], bond=BOND_SMALL, widest=84, tallest=38)
        self.view.setFixedWidth(84)
        layout.addWidget(self.view, 0, Qt.AlignmentFlag.AlignVCenter)
        words = QVBoxLayout()
        words.setSpacing(0)
        self.name = set_role(Elided(compound["name"]), "cardTitle")
        self.matched = set_role(Elided(other or compound["kind"]), "caption")
        words.addStretch()
        words.addWidget(self.name)
        words.addWidget(self.matched)
        words.addStretch()
        layout.addLayout(words, 1)

    def mark(self, current: bool):
        """Show this row as the one Enter would pick."""
        set_role(self, "card", selected="true" if current else "false", suggested="false")

    def mousePressEvent(self, event):
        self.choose()

    def choose(self, role: str | None = None):
        """Pick this compound: with ``role``, or after asking for one in a menu when the search has roles."""
        if role is None and self.roles:
            menu = QMenu(self)
            for value, text in self.roles:
                menu.addAction(f"Add as {text[0].lower()}{text[1:]}").setData(value)
            menu.setActiveAction(menu.actions()[0])   # so that Enter and the arrow keys work from the keyboard
            picked = menu.exec(self.mapToGlobal(self.rect().bottomLeft()) if self.isVisible() else QCursor.pos())
            if picked is None:
                return
            role = picked.data()
        self.chosen.emit(self.compound, role or "")


class NameSearch(QWidget):
    """A field to type a name, an abbreviation or a CAS number into; while the chemist types, a dropdown under it
    shows the three best matches, each with its drawing.

    Down and Up move through the rows, Enter picks the marked one, Tab picks the first, Escape closes the
    dropdown; a click picks a row. "N more" at the foot shows up to ten. ``roles`` (``SCHEME_ROLES``) makes a pick
    ask what the compound is in the scheme. ``picked`` gives the compound (``{"name", "smiles", "molblock", ...}``)
    and that role. Nothing typed here leaves the computer.
    """

    picked = Signal(dict, str)

    def __init__(self, roles=(), parent=None):
        super().__init__(parent)
        self.roles = tuple(roles)
        self.matches = []   # the Match of every compound shown
        self.current = 0    # the row Enter would pick
        self.limit = SHOWN  # rows shown: three, or ten after "more"
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self.field = QLineEdit()
        self.field.setPlaceholderText("Name, abbreviation or CAS number")
        self.field.setAccessibleName("Search for a compound by name, abbreviation or CAS number")
        self.field.setClearButtonEnabled(True)
        self.field.setToolTip("Suggests from the common compounds the app knows by name, abbreviation and CAS number: "
                              "solvents, reagents, catalysts and building blocks, for example DCM, HATU, 75-09-2. "
                              "Nothing you type is sent anywhere.")
        preload()   # the table is read on a thread of its own while the chemist starts typing
        layout.addWidget(self.field)
        # The dropdown is laid over the dialog under the field (a child of the window, in no layout): nothing in
        # the dialog moves when it opens, and it never takes the keyboard, so typing goes on in the field. A window
        # of its own took the field's focus as it opened.
        self.popup = QFrame(self)
        self.popup.hide()
        self.popup.setAccessibleName("Compounds suggested")
        self.popup.setObjectName("nameSearchDropdown")
        self.popup.setStyleSheet(f"#nameSearchDropdown {{ background: {COLORS['bg']}; border: 1px solid {COLORS['panel_rule']}; "
                                 "border-radius: 8px; }")
        popup = self.popup   # it lives in the window, so it is taken away with the search when the search goes first
        self.destroyed.connect(lambda: shiboken6.isValid(popup) and popup.deleteLater())
        self.rows = QVBoxLayout(self.popup)
        self.rows.setContentsMargins(4, 4, 4, 4)
        self.rows.setSpacing(3)
        self.none = set_role(QLabel(), "muted")   # in place of rows: why there are none
        self.none.setWordWrap(True)
        self.none.setContentsMargins(6, 4, 6, 4)
        self.more = set_role(QLabel(), "caption")  # under the rows: how many more there are
        self.more.setContentsMargins(6, 0, 6, 2)
        self.more.linkActivated.connect(lambda _: self.show_more())
        # Each search draws its rows; one search per pause in the typing, not one per key, keeps the field quick.
        self.pause = QTimer(self)
        self.pause.setSingleShot(True)
        self.pause.setInterval(PAUSE_MS)
        self.pause.timeout.connect(self._typed)
        self.field.textChanged.connect(self.pause.start)
        self.field.installEventFilter(self)

    # ---- what is shown ----------------------------------------------------------------------------------------

    def _typed(self):
        self.limit, self.current = SHOWN, 0
        self.find()

    def find(self):
        """Show what the typed text finds, in the dropdown under the field."""
        self.pause.stop()
        typed = self.field.text().strip()
        for old in (*self.matches, self.none, self.more):
            self.rows.removeWidget(old)
            old.hide()
        for old in self.matches:
            old.setParent(None)
            old.deleteLater()   # it may be handling the click that picked it
        found = search(typed, MOST + 1)
        self.matches = []
        for compound in found[:self.limit]:
            match = Match(compound, self.roles)
            match.chosen.connect(self._chosen)
            self.rows.addWidget(match)
            match.show()   # a row added to an open dropdown is shown only later by Qt, and would not count in its height
            self.matches.append(match)
        self.current = min(self.current, max(len(self.matches) - 1, 0))
        for place, match in enumerate(self.matches):
            match.mark(place == self.current)
        number = cas_number(typed)
        partial = bool(typed) and not re.search(r"[^\d\s\-]", typed) and number is None   # a CAS number not typed out yet
        if self.matches or not typed or partial:
            said = ""
        elif number == "":
            said = f"{typed} is not a valid CAS number: its last digit does not fit the others. Check the number."
        elif number:
            said = (f"No compound with CAS number {number} is among the {len(named_compounds()):,} common compounds the "
                    "app knows. Draw it, or type its SMILES.")
        else:
            said = (f"The app knows no compound of that name among its {len(named_compounds()):,} common compounds "
                    "(solvents, reagents, catalysts, building blocks). Draw this one, or type its SMILES.")
        self.none.setText(said)
        if said:
            self.rows.addWidget(self.none)
            self.none.show()
        beyond = len(found) - len(self.matches)
        if beyond > 0 and self.limit < MOST:
            self.more.setText(f'<a href="more">{"More" if beyond > MOST - SHOWN else f"{beyond} more"}…</a>')
            self.rows.addWidget(self.more)
            self.more.show()
        self._place(bool(self.matches or said))

    def _place(self, shown: bool):
        """Put the dropdown under the field, as wide as the field and over whatever the dialog has there, or take
        it away."""
        if not shown or not self.isVisible():
            self.popup.hide()
            return
        host = self.window()
        if self.popup.parentWidget() is not host:
            self.popup.setParent(host)
        self.popup.setFixedWidth(max(self.field.width(), 260))
        self.rows.activate()
        self.popup.setFixedHeight(self.rows.sizeHint().height())
        self.popup.move(self.field.mapTo(host, QPoint(0, self.field.height() + 2)))
        self.popup.show()
        self.popup.raise_()

    def show_more(self):
        """The foot of the dropdown was clicked: show up to ten matches."""
        self.limit = MOST
        self.find()

    def close_dropdown(self):
        self.popup.hide()

    # ---- the keyboard, and where the dropdown stands ------------------------------------------------------------

    def eventFilter(self, watched, event):
        kind = event.type()
        if (kind == QEvent.Type.KeyPress and self.pause.isActive()
                and event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter, Qt.Key.Key_Tab, Qt.Key.Key_Down, Qt.Key.Key_Up)):
            self._typed()   # a key that acts on the rows acts on those of what is typed now, not of a pause ago
        if kind == QEvent.Type.KeyPress and self.popup.isVisible():
            key = event.key()
            if key in (Qt.Key.Key_Down, Qt.Key.Key_Up) and self.matches:
                self.current = (self.current + (1 if key == Qt.Key.Key_Down else -1)) % len(self.matches)
                for place, match in enumerate(self.matches):
                    match.mark(place == self.current)
                return True
            if key in (Qt.Key.Key_Return, Qt.Key.Key_Enter, Qt.Key.Key_Tab) and self.matches:
                # Enter picks the marked row and Tab the first; neither reaches the dialog's own button.
                self.matches[0 if key == Qt.Key.Key_Tab else self.current].choose()
                return True
            if key == Qt.Key.Key_Escape:   # closes the dropdown, not the dialog
                self.close_dropdown()
                return True
        elif kind == QEvent.Type.FocusOut and not self.popup.underMouse():   # a click on a row is not a leaving
            self.close_dropdown()
        elif kind == QEvent.Type.FocusIn and self.field.text().strip():
            self.find()
        elif kind in (QEvent.Type.Resize, QEvent.Type.Move) and self.popup.isVisible():
            self._place(True)
        return False

    def hideEvent(self, event):
        self.close_dropdown()   # another tab, or the dialog closed
        super().hideEvent(event)

    def take_first(self):
        """Pick the best match of what is typed, as Tab does."""
        self.find()
        if self.matches:
            self.matches[0].choose()

    def _chosen(self, compound, role):
        self.field.clear()
        self.pause.stop()
        self.close_dropdown()
        self.picked.emit(compound, role)
