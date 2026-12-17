"""An explicit, rule-based reaction checklist; it is not a reaction prediction model.

This local checklist retains supplied structures and proposes: what each drawn reagent
turns into, and what it does to the other species (an electrophilic reagent
on N-H, O-H and activated ring positions; acyl transfer to the nucleophiles
in the flask; loss or swap of a leaving group); what light, the solvent and
the base do, and the condensations of the carbonyl compounds drawn
(`FLASK_STEPS`); a dihydro ring's loss of H2 to the aromatic ring
(`aromatized`); the other forms a drawn compound takes in this
flask (`forms`: conjugate acid, Lewis adduct, anhydride, boronate); the
small molecule that leaves in a ticked step (`_released`); the
reaction's own bond-forming step applied again (another site,
the product, two copies of one species); common side reactions of the
functional groups present; the other stereoisomers of each product; each
product with its new aromatic substituent at another ring position; and,
unticked, a second step of the reagent's rules on what the first made and a
wider set of cleavage, redox and bond-forming steps. It makes no
presence claim.
"""
from __future__ import annotations

import json
import re
from functools import lru_cache
from pathlib import Path

from .models import input_hash, timestamp


CHECKLIST_VERSION = "reaction-checklist-textbook-v1"   # textbook-v1: dataset-free textbook & bench-intuition byproduct rules
WITTIG_REFERENCE = "https://pubs.acs.org/doi/10.1021/ol0167053"

# What in the reaction conditions promotes a side reaction: words looked for in the conditions
# and workup text, and a SMARTS looked for among the drawn reagents.
CONDITIONS = {
    "acid": (("tfa", "hcl", "hbr", "hi", "h2so4", "hno3", "h3po4", "phosphoric", "tsoh", "ptsa", "msoh", "tfoh",
              "bf3", "tmsotf", "alcl3", "acoh", "acetic acid", "formic acid", "acid", "acidic"),
             "[$([OX2H1][CX3]=O),$([ClH,BrH,IH]),$([OX2H1]S(=O)(=O)*),$([OX2H1][N+](=O)[O-]),"
             "$([OX2H1]P(=O)([OX2H1])[OX2H1]),$([BX3](F)(F)F),$([Al,Ti,Sn](Cl)(Cl)Cl),$([SiX4][OX2]S(=O)(=O)C(F)(F)F)]"),
    "water or base": (("water", "h2o", "aq", "aqueous", "naoh", "lioh", "koh", "hydroxide", "nahco3", "na2co3",
                       "k2co3", "cs2co3", "k3po4", "nh4cl", "brine", "extraction", "extracted", "wash", "washed"),
                      "[$([OH2]),$([OH-]),$([OX1-]C(=O)[OX1-,OX2H1]),$([OX1-]P(=O)([OX1-,OX2H1])[OX1-,OX2H1])]"),
    "fluoride": (("tbaf", "fluoride", "hf", "csf", "kf", "tasf"), "[$([F-]),$([FH])]"),
    "palladium": (("pd", "pd2", "pdcl2", "palladium", "suzuki", "buchwald", "heck", "sonogashira", "negishi", "stille"), "[Pd]"),
    # The nitrogen of a nitrite has two neighbours; with three it is a nitro group, a nitrate or nitric acid, which
    # nitrate and do not nitrosate (observed in alkyl-nitrate nitration reactions).
    "nitrosating": (("nobf4", "nopf6", "nano2", "nitrite", "tbuono", "nocl", "nitrosonium"),
                    "[$(N#[O+]),$([#6]O[NX2]=O),$([O-][NX2]=O),$([OX2H][NX2]=O),$(Cl[NX2]=O)]"),
    "nitrating": (("hno3", "no2bf4", "nitric", "nitronium"),
                  "[$(O=[N+]=O),$([OX2H][N+](=O)[O-]),$([O-][N+](=O)[O-]),$([#6]O[N+](=O)[O-])]"),
    # Anything that can hand over fluoride, the counter-ions BF4- and PF6- included (Balz-Schiemann, acyl fluorides).
    "fluoride donor": (("bf4", "pf6", "nobf4", "nopf6", "dast", "tbaf", "fluoride", "hf", "csf", "kf"),
                       "[$([F-]),$([FH]),$([B-](F)(F)(F)F),$([P-](F)(F)(F)(F)(F)F),$(FS(F)(F)N)]"),
    "chloride": (("hcl", "chloride", "socl2", "cucl", "licl"), "[$([Cl-]),$([ClH]),$(ClS(=O)Cl),$(ClC(=O)C(=O)Cl)]"),
    "acyl activating": (("socl2", "oxalyl", "edc", "dcc", "hatu", "cdi", "t3p", "pocl3", "tfaa", "dppa"),
                        "[$(ClS(=O)Cl),$(ClC(=O)C(=O)Cl),$(N=C=N),$(O=C(n1ccnc1)n1ccnc1),$(ClP(=O)(Cl)Cl),$([PX4](=O)([OX2])([OX2])N=[N+]=[N-])]"),
    # No checklist rule asks for the next three; `activated_nitrogen` (candidate pool only) does.
    "bromide": (("hbr", "bromide", "libr", "cubr"), "[$([Br-]),$([BrH])]"),
    "iodide": (("hi", "iodide", "nai", "ki", "cui"), "[$([I-]),$([IH])]"),
    "hydride": (("lialh4", "lah", "nabh4", "libh4", "dibal", "dibalh", "hydride", "silane", "borane", "nabh3cn"),
                "[$([AlH4-]),$([BH4-]),$([AlH]),$([BH3-]),$([BH]),$([SiH])]"),
    # Irradiation, or a photocatalyst that is drawn: an iridium or ruthenium complex (not a ruthenium carbene), a
    # carbazolyl benzonitrile (4CzIPN) or an N-methylacridinium ion. A wavelength counts as a word ("427 nm").
    "light": ((r"\d+ ?nm", "led", "leds", "lamp", "kessil", "hv", "hν", "uv", "blue light", "visible light", "white light",
               "irradiation", "irradiated", "photocatalyst", "photoredox", "photochemical"),
              "[$([Ir]),$([Ru;!$([Ru]=[#6])]),$(c(C#N):c-n1c2ccccc2c2ccccc21),$([n+]([CH3])1c2ccccc2c(-c)c2ccccc12)]"),
    "oxidant": (("o2", "air", "oxygen", "ozone", "o3", "naio4", "kmno4", "oso4", "oxone", "h2o2", "tbhp", "mcpba",
                 "mno2", "naocl", "hypochlorite", "dmp", "dess-martin", "ibx", "ddq"),
                "[$(O=O),$([OX2H1][OX2]),$([#6][OX2][OX2][#6]),$([O-][O+]=O),$([O-,OX2H]I(=O)(=O)=O),"
                "$([IX3,IX5]([#8,F,Cl])[#8,F,Cl]),$([O-][Mn](=O)(=O)=O),$(O=[Mn]=O),$(O=[Os](=O)(=O)=O),$([OX1-,OX2H1]Cl)]"),
    "cleaving oxidant": (("ozone", "o3", "naio4", "periodate", "kmno4", "permanganate", "oso4", "osmium", "rucl3"),
                         "[$([O-][O+]=O),$([O-,OX2H]I(=O)(=O)=O),$([O-][Mn](=O)(=O)=O),$(O=[Os](=O)(=O)=O)]"),
    # An organic peroxide, persulfate or azo initiator makes radicals by itself; hydrogen peroxide does only with a
    # redox metal beside it (below), however it is written.
    "radical initiator": (("aibn", "(?<!hydrogen )peroxide", "dtbp", "tbhp", "persulfate", "k2s2o8", "bpo", "et3b"),
                          "[$(N#CC([CH3])([CH3])N=N),$([#6][OX2][OX2H1]),$([#6][OX2][OX2][#6]),$([OX1-,OX2H]S(=O)(=O)O[OX2])]"),
    # A peroxide with a metal, and polyoxometalates, count as radical conditions, as light does. A peroxide
    # with a redox metal (W, Fe, Cu, Mn, V) gives oxygen-centered radicals that abstract hydrogen; `named_conditions`
    # joins the two as "peroxide with a redox metal". A metal's bare symbol is a word only where it cannot be a unit
    # (no "w" or "v": watts and volts). A polyoxometalate (decatungstate) abstracts hydrogen itself; drawn, it is two
    # metal atoms bridged by oxygen.
    "peroxide": (("h2o2", "hydrogen peroxide", "peroxide", "tbhp", "mcpba", "peracid", "peracetic", "persulfate",
                  "k2s2o8", "na2s2o8", "oxone", "uhp"),
                 "[$([OX2H1][OX2H1]),$([#6][OX2][OX2H1]),$([#6][OX2][OX2][#6]),$([OX1-,OX2H]S(=O)(=O)O[OX2,OX1-])]"),
    "redox metal": (("tungstate", "tungsten", "na2wo4", "h2wo4", "wo3", "iron", "fe", "feso4", "fecl2", "fecl3", "copper", "cu",
                     "cuso4", "cucl", "cucl2", "cubr", "manganese", "mn", "mnso4", "vanadium", "vanadate", "vo", "v2o5"),
                    "[W,Fe,Cu,Mn,V]"),
    "polyoxometalate": (("decatungstate", "tbadt", "nadt", "polyoxometalate", "polyoxometallate", "w10o32", "phosphotungstic",
                         "phosphomolybdic", "silicotungstic"), "[W,Mo,V]~[#8]~[W,Mo,V]"),
    "boron trifluoride": (("bf3", "bf4", "hbf4", "nobf4", "no2bf4"), "[$([B-](F)(F)(F)F),$([BX3](F)(F)F),$([B-](F)(F)(F)[#8,#16,#7])]"),
    # A solvent that hands a chlorine atom to an aryl radical: a carbon with two or more chlorines.
    "chlorinated solvent": (("dcm", "ch2cl2", "cd2cl2", "chcl3", "cdcl3", "chloroform", "dichloromethane", "ccl4"), "[CX4;$(C(Cl)Cl)]"),
    "ammonia": (("nh3", "nh4", "ammonium", "ammonia", "nh4oac", "nh4cl", "nh4hco3", "nh4oh"),
                "[$([NH4+]),$([NH3;X3])]"),
    "strong base": (("nah", "kh", "lda", "lihmds", "nahmds", "khmds", "kotbu", "tbuok", "naotbu", "naome", "naoet",
                     "bu-li", "buli", "n-buli", "t-buli", "grignard"),
                    "[$([OX1-][CX4]),$([NX2-]),$([H-]),$([#6-;!$([C-]#N);!$([C-]#[O+])])]"),
    "base": (("et3n", "tea", "dipea", "hunig", "dbu", "dabco", "pyridine", "lutidine", "k2co3", "cs2co3", "na2co3",
              "nahco3", "k3po4", "naoh", "koh", "lioh", "koac", "naoac", "kotbu", "tbuok", "naome", "naoet", "nah",
              "lda", "lihmds", "nahmds", "khmds", "base", "basic"),
             "[$([OX1-]),$([NX2-]),$([H-]),$([O-]C(=O)[O-,OH]),$([nX2;!$(n[#8])]),$([NX3;H0;!$(N[#6]=[#7,#8,#16]);!$(N-a);!$(N-[#7,#8,#16])]),$([NX2;$(N=C[NX3])])]"),
    "copper": (("cu", "cui", "cubr", "cucl", "cucl2", "cuso4", "cu2o", "cu(oac)2", "copper", "ullmann", "sonogashira", "glaser"), "[Cu]"),
    "hydrogenation": (("h2", "hydrogen", "pd/c", "pt/c", "pto2", "raney", "rh/c", "ru/c", "hydrogenation", "hydrogenolysis"),
                      "[$([H][H]),$([Pt,Rh,Ir,Ni])]"),
    "isomerisation metal": (("pd", "pd/c", "pdcl2", "palladium", "rh", "rhodium", "ru", "ruthenium", "ir", "iridium", "pt", "ni", "raney"),
                            "[Pd,Pt,Rh,Ru,Ir,Ni]"),
    "organometallic": (("grignard", "mgbr", "mgcl", "mgi", "buli", "n-buli", "s-buli", "t-buli", "meli", "phli", "phmgbr", "memgbr"),
                       "[$([#6][Mg,Li]),$([#6-;!$([C-]#N);!$([C-]#[O+])])]"),
    "DMF or DMA": (("dmf", "dimethylformamide", "dma", "dmac", "dimethylacetamide"),
                   "[$([CX3H1](=O)N([CH3])[CH3]),$([CH3]C(=O)N([CH3])[CH3])]"),
    "carbonylating": (("cdi", "carbonyldiimidazole", "phosgene", "triphosgene", "dsc"),
                      "[$(O=C(n1ccnc1)n1ccnc1),$(ClC(=O)Cl),$(ClC(=O)OC(Cl)(Cl)Cl),$(O=C(ON1C(=O)CCC1=O)ON1C(=O)CCC1=O)]"),
    "aryl phosphine": (("pph3", "triphenylphosphine", "pd(pph3)4", "pd(pph3)2cl2", "pdcl2(pph3)2", "tetrakis"),
                       "[#15;!$([#15]=[#8,#16,#7])](c1ccccc1)(c1ccccc1)c1ccccc1"),
    "deoxychlorinating": (("socl2", "thionyl chloride", "pocl3", "pcl5", "pcl3", "oxalyl chloride"),
                          "[$(ClS(=O)Cl),$(ClP(=O)(Cl)Cl),$(ClP(Cl)Cl),$(ClC(=O)C(=O)Cl)]"),
    "deoxybrominating": (("pbr3", "pbr5", "pobr3", "sobr2", "phosphorus tribromide"),
                         "[$([Br][#15]([Br])[Br]),$(BrS(=O)Br)]"),
    "deoxyfluorinating": (("dast", "deoxofluor", "xtalfluor", "sf4", "pyfluor", "fluolead"),
                          "[$(FS(F)(F)N),$(F[S+](F)N),$(FC(F)(N)N),$(c1ccccn1S(=O)(=O)F)]"),
    "tert-butyl source": (("boc", "boc2o", "t-bu", "tert-butyl", "isobutylene"),
                          "[$([#7,#8]C(=O)OC([CH3])([CH3])[CH3]),$([#6;!$(C=O)][OX2]C([CH3])([CH3])[CH3]),$([CH2]=C([CH3])[CH3])]"),
    "azide": (("nan3", "tmsn3", "dppa", "diphenylphosphoryl azide", "sodium azide"),
              "[$([N-]=[N+]=[N-]),$(N=[N+]=[N-]),$([N-][N+]#N)]"),
}

_ACTIVE_O = "$(ON1C(=O)CCC1=O),$(Oc1c(F)c(F)c(F)c(F)c1F),$(Oc1ccc([N+](=O)[O-])cc1),$(On1nnc2ccccc12),$(On1nnc2cccnc12)"
_ANHYDRIDE_O = "$([OX2]([CX3]=O)[CX3]=O)"
_SNAR_EWG = "$([N+](=O)[O-]),$(C#N),$([CX3;!$(C[OX2H1]);!$(C[OX1-]);!$(C[#7])](=O)),$(S(=O)(=O)[#6,#7]),$(C(F)(F)F)"
_ARYL_HAL_OTF = "[F,Cl,Br,I,$(OS(=O)(=O)*)]"
_COUPLE_LG = "[Cl,Br,I,$(OS(=O)(=O)*)]"

# Side reactions proposed whenever a supplied reactant or product carries the functional group:
# (name, reaction SMARTS, why it happens, the CONDITIONS that promote it; None = always likely).
# The SMARTS is applied to one structure at a time, so it has one reactant template.
# Lactones are left out: RDKit would split the opened ring into two fragments.
SIDE_REACTIONS = [
    ("Ester hydrolysis", "[#6:4][CX3:1](=[O:2])[OX2;!R:3][#6;!$(C=O):5]>>[#6:4][C:1](=[O:2])O.[O:3][#6:5]",
     "Esters hydrolyse to the acid and the alcohol in aqueous acid or base, during the reaction or the workup.",
     ("water or base", "acid")),
    ("Boc removal", "[#7;!a:1]C(=O)OC([CH3])([CH3])[CH3]>>[#7:1]",
     "Acid cleaves a Boc carbamate to the free amine.", ("acid",)),
    ("Boc removal", "[n:1]C(=O)OC([CH3])([CH3])[CH3]>>[nH:1]",
     "Acid cleaves a Boc carbamate to the free N-H heterocycle.", ("acid",)),
    ("Aldehyde oxidation", "[#6:3][CX3H1:1]=[O:2]>>[#6:3][C:1](=[O:2])O",
     "Aldehydes oxidise to the carboxylic acid in air, during the reaction, the workup or storage.", None),
    ("Silyl ether cleavage", "[#6:1][OX2:2][SiX4]([#6])([#6])[#6]>>[#6:1][O:2]",
     "Fluoride or acid cleaves a silyl ether to the alcohol.", ("fluoride", "acid")),
    ("tert-Butyl ester cleavage", "[#6:1][CX3:2](=[O:3])OC([CH3])([CH3])[CH3]>>[#6:1][C:2](=[O:3])O",
     "Acid cleaves a tert-butyl ester to the carboxylic acid.", ("acid",)),
    ("Acid chloride hydrolysis", "[#6:1][CX3:2](=[O:3])Cl>>[#6:1][C:2](=[O:3])O",
     "Water turns an unreacted acid chloride into the carboxylic acid, during the reaction or the workup.", ("water or base",)),
    ("Protodeboronation", "[c:1][BX3]([OX2])[OX2]>>[c:1]",
     "Aryl boronic acids and esters lose boron for hydrogen in aqueous base, faster on electron-poor and heteroaryl rings.",
     ("water or base",)),
    ("Protodehalogenation", "[c:1][Br,I]>>[c:1]",
     "Palladium catalysts reduce some of an aryl bromide or iodide to the arene.", ("palladium",)),
    ("Alcohol dehydration", "[CX4;!H0:1][CX4:2]([#6:3])([#6:4])[OX2H]>>[C:1]=[C:2]([#6:3])[#6:4]",
     "Acid dehydrates a tertiary alcohol to the alkene.", ("acid",)),
    ("tert-Butyl ether cleavage", "[#6;!$(C=O):1][OX2:2]C([CH3])([CH3])[CH3]>>[#6:1][OH:2]",
     "Acid cleaves a tert-butyl ether to the alcohol or phenol.", ("acid",)),
    ("Anhydride or active ester hydrolysis", f"[#6:1][CX3:2](=[O:3])[{_ANHYDRIDE_O},{_ACTIVE_O}]>>[#6:1][C:2](=[O:3])O",
     "Water hydrolyses an anhydride or active ester to the carboxylic acid.", ("water or base", "acid")),
    ("Sulfonyl halide hydrolysis", "[#6:1][SX4:2](=[O:3])(=[O:4])[Cl,F]>>[#6:1][S:2](=[O:3])(=[O:4])O",
     "Water hydrolyses a sulfonyl halide to the sulfonic acid.", ("water or base",)),
    ("Isocyanate hydrolysis", "[#6:1][NX2:2]=[CX2]=[OX1]>>[#6:1][NH2:2]",
     "Water hydrolyses an isocyanate via the carbamic acid to the primary amine.", ("water or base",)),
    ("Boronate ester hydrolysis", "[#6:1][BX3:2]1[OX2][CX4]([#6])([#6])[CX4]([#6])([#6])[OX2]1>>[#6:1][B:2](O)O",
     "Water hydrolyses a pinacol boronate ester to the free boronic acid.", ("water or base", "acid")),
]
SMALLEST_FRAGMENT = 6   # heavy atoms; smaller pieces (methanol, acetic acid) leave on evaporation

# Less specific changes of one drawn structure. They are listed unticked: on 229 process reactions they found
# 18 more observed impurities at about six more candidates per reaction. One written
# with the CONDITIONS that bring it about is a ticked side product when the scheme names or draws one of them.
WIDER_REACTIONS = [(name, smarts, reason, tuple(promoted_by)) for name, smarts, reason, *promoted_by in (
    ("Amide hydrolysis", "[#6:1][CX3:2](=[O:3])!@[NX3:4]>>[#6:1][C:2](=[O:3])O.[N:4]", "Strong acid or base hydrolyses an amide."),
    ("Amide hydrolysis", "[#6:1][CX3:2](=[O:3])@[NX3:4]>>([#6:1][C:2](=[O:3])O.[N:4])",   # one product: the ring atoms belong to both ends
     "Strong acid or base opens a lactam to the amino acid."),
    ("Carbamate removal", "[#7;!a:1]C(=O)O[CX4]>>[#7:1]", "Cbz, Fmoc and related carbamates are cleaved to the amine."),
    ("Carbamate removal", "[n:1]C(=O)O[CX4]>>[nH:1]", "Cbz, Fmoc and related carbamates are cleaved to the free N-H heterocycle."),
    ("O-Benzyl removal", "[O:1][CH2]c1ccccc1>>[O:1]", "Hydrogenolysis or acid removes a benzyl ether or ester."),
    ("N-Benzyl removal", "[#7;!a:1][CH2]c1ccccc1>>[#7:1]", "Hydrogenolysis removes an N-benzyl group."),
    ("N-Benzyl removal", "[n:1][CH2]c1ccccc1>>[nH:1]", "Hydrogenolysis or strong acid removes an N-benzyl group from a heterocycle."),
    ("Aryl methyl ether cleavage", "[c:1][O:2][CH3]>>[c:1][O:2]", "Lewis or strong acids demethylate aryl methyl ethers."),
    ("Acetal hydrolysis", "[CX4:1]([OX2][#6])[OX2][#6]>>[C:1]=O", "Aqueous acid opens an acetal to the carbonyl compound."),
    ("Dechlorination", "[c:1]Cl>>[c:1]", "Hydrogenation and palladium catalysts reduce some aryl chlorides."),
    ("Nitro reduction", "[c:1][N+](=O)[O-]>>[c:1]N", "Reducing conditions turn a nitroarene into the aniline."),
    ("Alcohol oxidation", "[CX4;H1,H2:1][OX2H:2]>>[C:1]=[O:2]", "Oxidants and some catalysts oxidise an alcohol."),
    ("Carbonyl reduction", "[#6:1][CX3;!$(C[#7,#8]):2](=[O:3])>>[#6:1][C:2][O:3]", "Hydride reagents reduce a ketone or aldehyde."),
    ("Alkene reduction", "[CX3:1]=[CX3:2]>>[C:1][C:2]", "Hydrogenation reduces an alkene."),
    ("Decarboxylation", "[CX3:1](=[O:3])[CX4:2]C(=O)[OX2H1]>>[C:1](=[O:3])[C:2]", "A beta-keto or malonic acid loses carbon dioxide on warming."),
    ("Sulfide oxidation", "[#6:1][SX2:2][#6:3]>>[#6:1][S:2](=O)[#6:3]", "Oxidants and air turn a sulfide into the sulfoxide."),
    ("N-Oxide formation", "[$([NX3;!$(NC=O)]([#6])([#6])[#6]),$([nX2]):1]>>[*+:1][O-]", "Oxidants turn a tertiary amine or pyridine into its N-oxide."),
    ("Elimination", "[CX4;!H0:1][CX4:2][Cl,Br,I,$(OS(=O)(=O)*),$([OX2H])]>>[C:1]=[C:2]", "Base or acid eliminates HX or water to the alkene."),
    ("Nitrile hydration", "[#6:1][C:2]#[N:3]>>[#6:1][C:2](=O)[N:3]",
     "Hydroxide, strong acid or peroxide hydrates a nitrile to the primary amide; air under a photocatalyst gives peroxide.", "light", "oxidant"),
    ("Alkene cleavage", "[c:1][CX3:2]=[CX3]>>[c:1][C:2]=O",
     "Oxygen under light or a photocatalyst, ozone and other oxidants cleave an aryl alkene to the aryl aldehyde or ketone.", "light", "cleaving oxidant"),
    ("Imine hydrolysis", "[CX3;!R:1](=[NX2;!R:2][#6,#7,#8:3])>>[C:1]=O.[N:2][*:3]",
     "Water hydrolyses an imine, oxime or hydrazone to the carbonyl compound and amine."),
    ("Enamine hydrolysis", "[CX3;!R:1]=[CX3;!R:2][NX3;!$(N[C,S,P]=[O,S,N]);!$(N[#7,#8]):3]>>[C:1][C:2](=O).[N:3]",
     "Aqueous acid or water hydrolyses an enamine to the carbonyl compound and amine."),
    ("Alkyl halide hydrolysis", "[#6:2][CX4;H2,H1:1][Cl,Br,I,$(OS(=O)(=O)*)]>>[#6:2][C:1]O",
     "Water or hydroxide hydrolyses a reactive alkyl halide or sulfonate to the alcohol."),
    ("Alkene isomerisation", "[CX4;!H0;!$(C=O):1][CX3:2]=[CX3:3]>>[C:1]=[C:2][C:3]",
     "Transition metals, strong acid or strong base migrate an allylic double bond along the chain."),
    ("Partial nitro reduction", "[c:1][N+](=O)[O-]>>[c:1]NO",
     "Incomplete reduction of a nitroarene stops at the aryl hydroxylamine."),
    ("Sulfone oxidation", "[#6:1][SX3:2](=O)[#6:3]>>[#6:1][S:2](=O)(=O)[#6:3]",
     "Further oxidation turns a sulfoxide into the sulfone."),
    ("Boron oxidation to phenol", "[c:1][BX3]([OX2])[OX2]>>[c:1]O",
     "Peroxide or air with metal catalysts oxidises an aryl boron reagent to the phenol."),
    ("N-Dealkylation", "[#7;!a;!$(N[C,S,P]=[O,S,N]);!$(N=*);!$(N~[#7,#8]);H0,H1:1][$([CH3]),$([CH2]c1ccccc1),$([CH2][CH]=[CH2])]>>[#7:1]",
     "Oxidative, catalytic or acidic conditions cleave an N-methyl, N-benzyl or N-allyl group."),
    ("SNAr hydrolysis",
     f"[c;$(c:c-[{_SNAR_EWG}]),$(c:c:c:c-[{_SNAR_EWG}]),$(c:[nX2]),$(c:c:c:[nX2]):1][F,Cl,Br]>>[c:1]O",
     "Water or hydroxide displaces a halide on an electron-poor aromatic or 2-/4-azine ring."),
    ("Retro-aldol cleavage", "[#6:1][CX4:2]([OX2H1])[CX4;H2,H1:3][CX3:4](=[O:5])[#6,#8:6]>>[#6:1][C:2]=O.[C:3][C:4](=[O:5])[*:6]",
     "Base or heat cleaves a beta-hydroxy carbonyl compound back to the carbonyl and enolate partners."),
    ("Retro-Knoevenagel cleavage",
     "[c,CX4:1][CH1:2]=[C;$(C([$(C=O),$(C#N),$([N+](=O)[O-]),$(S(=O)=O)])[$(C=O),$(C#N),$([N+](=O)[O-]),$(S(=O)=O)]):3]>>[*:1][CH:2]=O.[CH2:3]",
     "Water reverses an alkylidene condensation back to the aldehyde and active methylene compound."),
    ("Alkene epoxidation", "[CX3;!$(C=O):1]=[CX3;!$(C=O):2]>>[C:1]1O[C:2]1",
     "Peracids and oxidants epoxidise an alkene to the oxirane.", "oxidant", "peroxide"),
    ("Baeyer-Villiger oxidation", "[#6:1]-[CX3;!$(C([#7,#8])):2](=[O:3])-[#6:4]>>[#6:1][C:2](=[O:3])O[#6:4]",
     "Peracids and peroxides insert oxygen beside a ketone carbonyl to give the ester or lactone.", "peroxide"),
    ("Trityl cleavage", "[#7,#8,#16;!a:1][CX4](c1ccccc1)(c1ccccc1)c1ccccc1>>[*:1]",
     "Mild acid cleaves an O-, N- or S-trityl protecting group."),
    ("Trityl cleavage", "[n:1][CX4](c1ccccc1)(c1ccccc1)c1ccccc1>>[nH:1]",
     "Mild acid cleaves an N-trityl group from a heterocycle."),
    ("S-Benzyl removal", "[SX2:1][CH2]c1ccccc1>>[SH1:1]",
     "Acid or reductive cleavage removes an S-benzyl group."),
    ("Sulfonamide cleavage", "[#7;!a:1][SX4](=O)(=O)[#6]>>[#7:1]",
     "Strong acid, nucleophiles or reductants cleave an N-sulfonyl (Ts, Ns, Ms) protecting group."),
    ("Sulfonamide cleavage", "[n:1][SX4](=O)(=O)[#6]>>[nH:1]",
     "Strong acid, base or nucleophiles cleave an N-sulfonyl (Ts, Ns, Ms) group from a heterocycle."),
    ("Protodecarboxylation", "[c:1]C(=O)[OX2H1]>>[c:1]",
     "Heat, acid, base or metal catalysts decarboxylate aromatic and heteroaromatic carboxylic acids."),
    ("Curtius rearrangement to isocyanate", "[#6:1][CX3](=O)N=[N+]=[N-]>>[#6:1]N=C=O",
     "Heating an acyl azide rearranges it with loss of N2 to the isocyanate (Curtius)."),
    ("Curtius hydrolysis to amine", "[#6:1][CX3](=O)N=[N+]=[N-]>>[#6:1]N",
     "Curtius rearrangement of an acyl azide followed by hydrolysis gives the primary amine."),
)]

# What a drawn reagent turns into: (name, reaction SMARTS with one reactant, why).
REAGENT_FATES = [
    ("Urea from the carbodiimide", "[#6:1][N:2]=C=[N:4][#6:5]>>[#6:1][N:2]C(=O)[N:4][#6:5]",
     "A carbodiimide coupling reagent ends as its urea."),
    ("Phosphine oxide", "[PX3;!$(P~[#8]):1]>>O=[P:1]", "Phosphines end as the phosphine oxide (Mitsunobu, Staudinger, Appel, air)."),
    ("Reduced azodicarboxylate", "[#8:1][C:2](=[O:3])[N:4]=[N:5][C:6](=[O:7])[#8:8]>>[#8:1][C:2](=[O:3])[N:4][N:5][C:6](=[O:7])[#8:8]",
     "A Mitsunobu azodicarboxylate ends as the hydrazine dicarboxylate."),
    ("Imide from the N-halo imide", "[C:1](=[O:2])[N:3]([Cl,Br,I])[C:4]=[O:5]>>[C:1](=[O:2])[NH:3][C:4]=[O:5]",
     "NBS, NCS and NIS end as succinimide; other N-halo imides likewise."),
    ("Tetramethylurea", "[CH3][N]([CH3])[C:1](=[N+]([CH3])[CH3])[O,N]>>CN(C)[C:1](=O)N(C)C", "Uronium coupling reagents (HATU, HBTU, TBTU) release tetramethylurea."),
    ("Hydroxy-triazole from the coupling reagent", "[CH3][N]([CH3])[C](=[N+]([CH3])[CH3])[O:1][n:2]>>[OH:1][n:2]",
     "Uronium coupling reagents release HOBt or HOAt."),
    ("Acid from the peracid", "[#6:1][C:2](=[O:3])O[OH]>>[#6:1][C:2](=[O:3])O", "A peracid ends as its carboxylic acid."),
    ("Sulfonic acid", "[#6:1][S:2](=[O:3])(=[O:4])Cl>>[#6:1][S:2](=[O:3])(=[O:4])O", "Water turns unreacted sulfonyl chloride into the sulfonic acid."),
    ("Acid from the acylating agent", "[#6:1][C:2](=[O:3])[Cl,$(O(C=O)C=O)]>>[#6:1][C:2](=[O:3])O",
     "Water turns an unreacted acid chloride or anhydride into the carboxylic acid."),
    ("Alcohol from the alkyl halide", "[CX4:1][Cl,Br,I]>>[C:1]O", "Aqueous base hydrolyses some of an alkyl halide to the alcohol."),
    ("Imidazole from CDI", "O=C(n1ccnc1)n1ccnc1>>c1c[nH]cn1", "Carbonyldiimidazole releases imidazole."),
    ("N-Hydroxysuccinimide", "[#6,#8][CX3](=O)ON1C(=O)CCC1=O>>ON1C(=O)CCC1=O", "An N-hydroxysuccinimide active ester or carbonate releases N-hydroxysuccinimide."),
    ("Silanol", "[#6:1][Si:2]([#6:3])([#6:4])[Cl,$(OS(=O)(=O)C(F)(F)F)]>>[#6:1][Si:2]([#6:3])([#6:4])O",
     "Water turns a silyl chloride or triflate into the silanol."),
    ("Pinacol", "[BX3]1O[C:1](C)(C)C(C)(C)O1>>C[C:1](C)(O)C(C)(C)O", "Pinacol boronates release pinacol."),
    ("Arene from the boron reagent", "[c:1][BX3]>>[c:1]", "Aryl boron reagents lose boron for hydrogen."),
]

# What a drawn reagent does to the other species in the flask: (name, the CONDITIONS it needs, all of them,
# reaction SMARTS with one reactant, why). Written from the kind of reagent and the functional group, not from
# the name of a reaction. They start ticked: the reagent is there to do this, or does it as readily.
_ACTIVATED_CH = "[cH;$([cH]:c-[NX3,OX2]),$([cH]:c:c:c-[NX3,OX2]):1]"   # ortho or para to an N or O substituent
REAGENT_ACTIONS = [
    ("N-Nitrosation", ("nitrosating",), "[NX3;H1;!$(N[#7,#8]);!$(N=*):1]([#6:2])[#6:3]>>[N:1]([#6:2])([#6:3])N=O",
     "A nitrosating agent turns the N-H of a secondary amine or amide into N-N=O."),
    ("N-Nitrosation", ("nitrosating",), "[#6:4][CX3:1](=[O:2])[NH2:3]>>[#6:4][C:1](=[O:2])[NH:3]N=O",
     "A nitrosating agent attacks a primary amide at nitrogen."),
    ("Diazotisation", ("nitrosating",), "[c:1][NH2]>>[c:1][N+]#N", "A nitrosating agent turns a primary aromatic amine into the diazonium ion."),
    ("Diazonium ion from the anilide", ("nitrosating",), "[c:1][NX3;H1:2][CX3](=O)[#6]>>[c:1][N+:2]#N",
     "An N-nitroso anilide rearranges to the aryl diazonium carboxylate."),
    ("Deamination to the acid", ("nitrosating",), "[#6:3][CX3:1](=[O:2])[NH2]>>[#6:3][C:1](=[O:2])O",
     "Nitrosation of a primary amide gives an acyl diazonium ion, which loses nitrogen to water."),
    ("Alkyl nitrite", ("nitrosating",), "[CX4:1][OX2H]>>[C:1]ON=O", "A nitrosating agent turns an alcohol into its nitrite ester."),
    ("Ring nitrosation", ("nitrosating",), _ACTIVATED_CH + ">>[c:1]N=O", "A nitrosating agent substitutes an activated ring ortho or para to nitrogen or oxygen."),
    ("Ring nitration", ("nitrosating",), _ACTIVATED_CH + ">>[c:1][N+](=O)[O-]",
     "Nitrosonium salts also nitrate activated rings, by nitrosation and oxidation or through nitrogen dioxide."),
    ("Ring nitration", ("nitrating",), "[cH:1]>>[c:1][N+](=O)[O-]", "A nitrating agent substitutes an aromatic C-H."),
    ("Acyl fluoride", ("nitrosating", "fluoride donor"), "[#6:3][CX3:1](=[O:2])[NH2]>>[#6:3][C:1](=[O:2])F",
     "The acyl diazonium ion from a primary amide takes fluoride from the fluoride source or the counter-ion."),
    ("Acyl fluoride", ("fluoride donor",), "[#6:3][CX3:1](=[O:2])[Cl,$(O(C=O)C=O)]>>[#6:3][C:1](=[O:2])F",
     "Fluoride displaces the leaving group of an acid chloride or anhydride."),
    ("Acyl fluoride", ("acyl activating", "fluoride donor"), "[#6:3][CX3:1](=[O:2])[OX2H1]>>[#6:3][C:1](=[O:2])F",
     "An activated carboxylic acid takes fluoride from the fluoride source."),
    ("Acid chloride", ("acyl activating", "chloride"), "[#6:3][CX3:1](=[O:2])[OX2H1]>>[#6:3][C:1](=[O:2])Cl",
     "A chlorinating agent turns a carboxylic acid into the acid chloride."),
    ("Nitrile from the amide", ("acyl activating",), "[#6:3][CX3:1](=O)[NH2:2]>>[#6:3][C:1]#[N:2]", "Activating agents dehydrate a primary amide."),
    ("Ester reduction to alcohol", ("hydride",), "[#6:1][CX3:2](=[O:3])[OX2][#6]>>[#6:1][CH2:2][OH:3]",
     "Strong hydride reagents reduce an ester to the primary alcohol."),
    ("Acid reduction to alcohol", ("hydride",), "[#6:1][CX3:2](=[O:3])[OX2H1]>>[#6:1][CH2:2][OH:3]",
     "Hydride or borane reagents reduce a carboxylic acid to the primary alcohol."),
    ("Amide reduction to amine", ("hydride",), "[#6:1][CX3:2](=O)[NX3:3]>>[#6:1][CH2:2][N:3]",
     "Strong hydride reagents deoxygenate an amide to the amine."),
    ("Nitrile reduction to primary amine", ("hydride",), "[#6:1][CX2:2]#[NX1:3]>>[#6:1][CH2:2][NH2:3]",
     "Hydride reagents reduce a nitrile to the primary amine."),
    ("Dimethylamine substitution from amide solvent", ("DMF or DMA",),
     f"[c;$(c:c-[{_SNAR_EWG}]),$(c:c:c:c-[{_SNAR_EWG}]),$(c:[nX2]),$(c:c:c:[nX2]):1][F,Cl,Br,$([N+](=O)[O-]),$(S(=O)(=O)[CH3])]>>[c:1]N(C)C",
     "Trace dimethylamine from DMF or DMA displaces an activated leaving group on an electron-poor ring."),
    ("Phenyl transfer from phosphine ligand", ("palladium", "aryl phosphine"), f"[c:1]{_COUPLE_LG}>>[c:1]-c1ccccc1",
     "Palladium catalysts bearing triphenylphosphine ligands scramble phenyl and substrate aryl groups."),
    ("Deoxychlorination", ("deoxychlorinating",), "[CX4:1][OX2H1]>>[C:1]Cl",
     "Thionyl chloride, POCl3 or oxalyl chloride converts an alcohol into the alkyl chloride."),
    ("Heteroarene deoxychlorination", ("deoxychlorinating",), "[c;$(c:[nX2,nH]),$(c:c:c:[nX2,nH]):1][OX2H1]>>[c:1]Cl",
     "POCl3 or SOCl2 converts a 2- or 4-hydroxyazine (pyridone/pyrimidinone) into the chloroazine."),
    ("Lactam deoxychlorination", ("deoxychlorinating",), "[c:1](=[OX1])[nH:2]>>[c:1](Cl)[nH0:2]",
     "POCl3 or SOCl2 converts a 2- or 4-pyridone/pyrimidinone tautomer into the chloroazine."),
    ("Deoxybromination", ("deoxybrominating",), "[CX4:1][OX2H1]>>[C:1]Br",
     "Phosphorus tribromide converts an alcohol into the alkyl bromide."),
    ("Deoxyfluorination of alcohol", ("deoxyfluorinating",), "[CX4:1][OX2H1]>>[C:1]F",
     "Deoxyfluorinating reagents (DAST, Deoxofluor) convert an alcohol into the alkyl fluoride."),
    ("Gem-difluorination of carbonyl", ("deoxyfluorinating",), "[#6:1][CX3;!$(C([#7,#8])):2](=O)>>[#6:1][C:2](F)F",
     "Deoxyfluorinating reagents convert an aldehyde or ketone into the gem-difluoride."),
    ("Friedel-Crafts tert-butylation", ("acid", "tert-butyl source"),
     "[cH;$([cH]1[c,n][c,n][nH,o,s]c1),$([cH]1[nH,o,s][c,n][c,n]c1),$([cH]:c-[OX2,NX3,SX2]),$([cH]:c:c:c-[OX2,NX3,SX2]):1]>>[c:1]C(C)(C)C",
     "tert-Butyl cations released during acidic Boc or tert-butyl cleavage alkylate electron-rich aromatic rings."),
    ("Curtius isocyanate from carboxylic acid", ("azide", "acyl activating"), "[#6:1][CX3](=O)[OX2H1]>>[#6:1]N=C=O",
     "Activation of a carboxylic acid in the presence of azide forms the acyl azide, which rearranges to the isocyanate."),
]
# What the flask as a whole allows, its solvent, base and light included: (name, the CONDITIONS it needs, all of them,
# reaction SMARTS, why, whether it starts ticked). A rule with one reactant is applied to every drawn species, reagents
# and solvents too; one with two reactants to every ordered pair of them. The solvent rules name the solvent
# molecule exactly, so a larger amide or nitrile in the flask is not taken for one.
_AMIDE_SOLVENT_CH = ("[CX4;$([CH3]N([CH3])[CX3H1]=O),$([CH3]N([CH3])C(=O)[CH3]),$([CH3]N1C(=O)[CH2][CH2][CH2]1),"
                     "$([CH2]1N([CH3])C(=O)[CH2][CH2]1):1]")   # the carbon beside nitrogen of DMF, DMA or NMP
_TERTIARY_AMINE = "[NX3;H0;!$(N-[C,S,P]=[O,S,N]);!$(N-a);!$(N-[#7,#8]):1]"
_EWG = "$(C=O),$(C#N),$([N+](=O)[O-]),$(S(=O)=O)"
_ALDEHYDE = "[c,CX4:1][CX3H1:2]=O"
_PRIMARY_AMINE = "[NX3;H2;!$(N[C,S]=[O,S,N,C]);!$(N[#7,#8]):10][#6:11]"
_AZINE_POSITION = "$(c:[nX2]),$(c:c:c:[nX2])"   # the 2- or 4-position of a pyridine-like ring
_SOLVENT_RADICAL = "Under light or a photocatalyst an amide solvent (DMF, DMA, NMP) gives the radical on the carbon beside its nitrogen, which "
FLASK_STEPS = [
    ("[2+2] dimer", ("light",), "[CX3;$(C-c):1]=[CX3:2].[CX3;$(C-c):3]=[CX3:4]>>[C:1]1[C:2][C:4][C:3]1",
     "Light or a photocatalyst joins two aryl alkenes head to head, to the cis and trans 1,2-diarylcyclobutanes.", True),
    ("[2+2] dimer", ("light",), "[CX3;$(C-C=O);!$(C-c):1]=[CX3:2].[CX3;$(C-C=O);!$(C-c):3]=[CX3:4]>>[C:1]1[C:2][C:4][C:3]1",
     "Light or a photocatalyst joins two enones or acrylates to the cyclobutane, here head to head.", True),
    ("[2+2] dimer", ("light",), "[CX3;$(C-C=O);!$(C-c):1]=[CX3:2].[CX3;$(C-C=O);!$(C-c):3]=[CX3:4]>>[C:1]1[C:2][C:3][C:4]1",
     "Light or a photocatalyst joins two enones or acrylates to the cyclobutane, here head to tail.", True),
    ("Amide solvent added to the alkene", ("light",),
     _AMIDE_SOLVENT_CH + ".[CX3;!$(C-[c,$(C=O),$(C#N)]):5]=[CX3;$(C-[c,$(C=O),$(C#N)]):6]>>[C:1][C:5][C:6]",
     _SOLVENT_RADICAL + "adds to the far carbon of an aryl or electron-poor alkene.", True),
    ("Amide solvent in place of the cyano group", ("light",), _AMIDE_SOLVENT_CH + ".[c:5][CX2]#[NX1]>>[C:1][c:5]",
     _SOLVENT_RADICAL + "takes the place of the cyano group of an aryl nitrile.", True),
    ("Amide solvent on the electron-poor ring", ("light",),
     _AMIDE_SOLVENT_CH + ".[cH;$(c:c-[$(C#N),$(C=O),$([N+](=O)[O-]),$(C(F)(F)F)]),$(c:[nX2]),$(c:c:c:[nX2]):5]>>[C:1][c:5]",
     _SOLVENT_RADICAL + "substitutes a C-H beside an electron-withdrawing group, or at the 2- or 4-position of a pyridine.", True),
    ("Symmetrical urea", ("carbonylating",),
     "[NX3;H2,H1;!$(N[C,S,P]=[O,S,N]);!$(N[#7,#8]):1].[NX3;H2,H1;!$(N[C,S,P]=[O,S,N]);!$(N[#7,#8]):2]>>[N:1]C(=O)[N:2]",
     "A carbonylating reagent (CDI, phosgene, triphosgene, DSC) joins two amine molecules to the symmetrical urea.", True),
    ("Alkyne homocoupling", ("copper",), "[CX2H1:1]#[CX2:2].[CX2H1:3]#[CX2:4]>>[C:2]#[C:1][C:3]#[C:4]",
     "Copper and air oxidatively couple two terminal alkynes to the 1,3-diyne (Glaser).", True),
    ("Nitrile reduction to primary amine", ("hydrogenation",), "[#6:1][CX2:2]#[NX1:3]>>[#6:1][CH2:2][NH2:3]",
     "Catalytic hydrogenation reduces a nitrile to the primary amine.", True),
    ("Secondary amine dimer from nitrile reduction", ("hydrogenation",),
     "[#6:1][CX2:2]#[NX1:3].[#6:4][CX2:5]#[NX1]>>[#6:1][CH2:2][NH:3][CH2:5][#6:4]",
     "Transimination during nitrile hydrogenation couples two equivalents into the symmetrical secondary amine.", True),
    ("Secondary amine dimer from nitrile reduction", ("hydride",),
     "[#6:1][CX2:2]#[NX1:3].[#6:4][CX2:5]#[NX1]>>[#6:1][CH2:2][NH:3][CH2:5][#6:4]",
     "Transimination during nitrile reduction couples two equivalents into the symmetrical secondary amine.", False),
    # Condensations of a carbonyl compound with ammonia, an amine, an alcohol or an acidic C-H, and the hydrolysis of a
    # halo-azine. None names a ring system or a named reaction: each needs only the functional groups it draws.
    ("Enamine from ammonia and the 1,3-dicarbonyl", ("ammonia",),
     "[#6:1][CX3:2](=[O:3])[CH2:4][CX3:5](=[O:6])[#8,#6:7]>>[#6:1]/[C:2](N)=[CH:4]/[C:5](=[O:6])[#8,#6:7]",
     "Ammonia condenses with a 1,3-dicarbonyl compound at its ketone, to the conjugated enamine (a beta-enaminone or beta-enamino ester).", True),
    ("Enamine from the amine and the 1,3-dicarbonyl", (),
     _PRIMARY_AMINE + ".[#6:1][CX3:2](=[O:3])[CH2:4][CX3:5](=[O:6])[#8,#6:7]>>[#6:1]/[C:2]([N:10][#6:11])=[CH:4]/[C:5](=[O:6])[#8,#6:7]",
     "A primary amine condenses with a 1,3-dicarbonyl compound at its ketone, to the conjugated enamine.", True),
    ("Condensation at the active methylene", (), f"{_ALDEHYDE}.[CH2;$(C([{_EWG}])[{_EWG}]):6]>>[*:1][CH:2]=[C:6]",
     "An aldehyde condenses with a CH2 between two electron-withdrawing groups (carbonyl, nitrile, nitro, sulfonyl) and "
     "loses water, to the alkylidene compound (Knoevenagel).", True),
    ("Condensation at the active methylene", (),
     f"{_ALDEHYDE}.[OX2H1:3][CX3:4]=[CX3H1:5][CX3:6]=[O:7]>>[*:1][CH:2]=[C:5]([C:4]=[O:3])[C:6]=[O:7]",
     "An aldehyde condenses with a 1,3-dicarbonyl compound, here drawn as its enol, and loses water, to the alkylidene "
     "compound (Knoevenagel).", True),
    ("Condensation at the ketone's alpha carbon", (),
     "[c:1][CX3H1:2]=O.[CH3,CH2;!$(C(C=O)C=O):6][CX3;$(C([#6])[#6]);!$(C(=O)[CH2]C=O);!$(C(=O)C=C[OX2H1]):7]=[O:8]>>[c:1][CH:2]=[C:6][C:7]=[O:8]",
     "An aryl aldehyde condenses with the carbon beside a ketone and loses water, to the enone (aldol condensation). A "
     "1,3-dicarbonyl compound reacts at its CH2 instead, so its ketone is left to that rule.", True),
    ("Condensation at the vinylogous methyl", (),
     "[c:1][CX3H1:2]=O.[CH3:3][CX3:4]=[CX3:5][CX3:6]=[O:7]>>[c:1]/[CH:2]=[CH:3]/[C:4]=[C:5][C:6]=[O:7]",
     "A methyl group at the far end of an enone, enoate or enaminone is acidic through the double bond; an aryl aldehyde "
     "condenses there and loses water, to the styryl compound.", True),
    ("Condensation at the methyl of an azine", (), f"[c:1][CX3H1:2]=O.[CH3:3][c;{_AZINE_POSITION}:4]>>[c:1]/[CH:2]=[CH:3]/[c:4]",
     "A methyl group at the 2- or 4-position of a pyridine-like ring is acidic; an aryl aldehyde condenses there and "
     "loses water, to the styryl compound.", True),
    ("Acetal from the alcohol", (), f"{_ALDEHYDE}.[CX4:3][OX2H1:4]>>[*:1][CH:2]([O:4][C:3])O[C:3]",
     "An aldehyde equilibrates with an alcohol to the dialkyl acetal.", False),
]
# A step of the whole flask that no single reaction SMARTS draws, because the ring may hold nitrogen, oxygen or sulfur
# at any position (`aromatized`): (name, why). Ticked when a hydrogen leaves nitrogen or the scheme names an oxidant.
AROMATIZATION = ("Aromatization by loss of H2",
                 "A five- or six-membered ring one H2 short of an aromatic ring (a dihydropyridine, a pyrazoline, a "
                 "cyclohexadiene) loses it to air or an oxidant. An N-H dihydro-azine does so on standing in air.")
MOST_SECOND_STEPS = 40   # second steps listed for one scheme, unticked
# What leaves in a step without being a compound a tube or an LC-MS run shows (canonical SMILES): carbon dioxide and
# carbonic acid, carbon monoxide, hydrogen cyanide, formaldehyde, ethylene, isobutene.
NOT_A_COMPOUND = frozenset(("O=C=O", "O=C(O)O", "[C-]#[O+]", "C#N", "C=O", "C=C", "C=C(C)C"))
NOT_PROMOTED = " Nothing in the scheme promotes it, so it starts unticked."
# Alcohols and ketones that a conditions or work-up text names without drawing them: (words, the structure, what a
# hydride reagent in the flask makes of it). A quench is a nucleophile in the flask.
WORKUP_SPECIES = [
    (("methanol", "meoh"), "CO", None), (("ethanol", "etoh"), "CCO", None),
    (("isopropanol", "iproh", "i-proh", "2-propanol", "ipa"), "CC(C)O", None),
    (("tert-butanol", "t-buoh", "tbuoh", "kotbu", "tbuok", "naotbu"), "CC(C)(C)O", None),
    (("acetone",), "CC(C)=O", "CC(C)O"),
]
_TRANSITION = frozenset((*range(21, 30), *range(39, 48), *range(57, 80)))   # atomic numbers; zinc, cadmium and mercury are left out
# Anions that hold carbon and stand beside a complex without being bound to its metal.
_SPECTATOR_ANION = "[$([O-]S(=O)(=O)C(F)(F)F),$([N-](S(=O)(=O)C(F)(F)F)S(=O)(=O)C(F)(F)F),$([B-](c)(c)(c)c),$([O-]S(=O)(=O)c)]"
# Other forms of one compound: (name, the CONDITIONS that bring it about, any one of them; () = always, reaction SMARTS
# whose first reactant is the compound, why). A second reactant is looked for among the drawn species of the flask.
_BORONIC_ACID = "[#6:{0}][BX3:{1}]([OX2H])[OX2H]"
FORMS = [
    ("Boroxine (anhydride of the boronic acid)", (),
     ".".join(_BORONIC_ACID.format(a, b) for a, b in ((1, 2), (3, 4), (5, 6))) + ">>[#6:1][B:2]1O[B:4]([#6:3])O[B:6]([#6:5])O1",
     "Three molecules of a boronic acid lose water to the six-membered anhydride, in the flask, on drying and in CDCl3."),
    ("Boronate (hydroxide on boron)", ("water or base",), "[#6:1][BX3:2]([OX2H:3])[OX2H:4]>>[#6:1][B-:2]([O:3])([O:4])O",
     "Hydroxide binds to the boron of a boronic acid: the four-coordinate boronate, drawn as its anion."),
    ("Boronate (carboxylate on boron)", (),
     "[#6:1][BX3:2]([OX2H:3])[OX2H:4].[CX3:5](=[O:6])[OX1-:7]>>[#6:1][B-:2]([O:3])([O:4])[O+0:7][C:5]=[O:6]",
     "A carboxylate in the flask binds to the boron of a boronic acid: the four-coordinate boronate, drawn as its anion."),
    ("BF3 adduct", ("boron trifluoride",), "[nX2;!$(n[#8]):1]>>[n+:1][B-](F)(F)F",
     "Boron trifluoride, free or released from tetrafluoroborate, binds to the nitrogen of a pyridine or another azine."),
]
# Symmetrical anhydride from two molecules of an acid that is drawn or made by a rule above, when its acyl group is activated.
ANHYDRIDE = ("Anhydride", "[#6:1][CX3:2](=[O:3])[OX2H1].[#6:4][CX3:5](=[O:6])[OX2H1:7]>>[#6:1][C:2](=[O:3])[O:7][C:5](=[O:6])[#6:4]",
             "An activated acyl group is taken by a second molecule of the carboxylic acid.")
# What becomes of a diazonium ion that is drawn or made by a rule above: (name, the CONDITIONS it needs, SMARTS, why).
# With no condition it is listed unticked.
DIAZONIUM_FATES = [
    ("Aryl fluoride from the diazonium ion", ("fluoride donor",), "[c:1][N+]#N>>[c:1]F", "An aryl diazonium ion takes fluoride from its counter-ion (Balz-Schiemann)."),
    ("Aryl chloride from the diazonium ion", ("chloride",), "[c:1][N+]#N>>[c:1]Cl", "An aryl diazonium ion takes chloride."),
    ("Aryl chloride from the diazonium ion", ("chlorinated solvent",), "[c:1][N+]#N>>[c:1]Cl",
     "The aryl radical from a diazonium ion takes a chlorine atom from a chlorinated solvent (dichloromethane, chloroform, CDCl3)."),
    ("Phenol from the diazonium ion", ("water or base",), "[c:1][N+]#N>>[c:1]O", "Water turns an aryl diazonium ion into the phenol."),
    ("Arene from the diazonium ion", (), "[c:1][N+]#N>>[c:1]", "An aryl diazonium ion loses nitrogen for hydrogen."),
]
# Nitrogens of a reagent used as a base: pyridine-type, tertiary aliphatic amine, amidine or guanidine. A primary or
# secondary amine is a nucleophile in most schemes and is left to the bond-forming rules.
BASIC_NITROGEN = "[$([nX2;!$(n[#8])]),$([NX3;H0;!$(N[#6]=[#7,#8,#16]);!$(N-a);!$(N-[#7,#8,#16])]),$([NX2;$(N=C[NX3])])]"

# Steps in which two species from the flask meet: (name, reaction SMARTS with two reactants).
_NH = "[#7;!H0;!$([#7]=[!#6]);!$([#7][#8]):1]"
_OH = "[OX2H;!$(OC=O):1]"
_LEAVING = "[Cl,Br,I,$(OS(=O)(=O)*)]"
_ACYL = f"[CX3:2](=[O:3])[Cl,Br,F,{_ANHYDRIDE_O},{_ACTIVE_O},$(n1ccnc1)]"
_ACYL5 = f"[CX3:5](=[O:6])[Cl,Br,F,{_ANHYDRIDE_O},{_ACTIVE_O},$(n1ccnc1)]"
BOND_FORMING = [
    ("N-Alkylation", f"{_NH}.[CX4:2]{_LEAVING}>>[#7:1][C:2]"),
    ("O-Alkylation", f"[OX2H:1].[CX4:2]{_LEAVING}>>[O:1][C:2]"),
    ("S-Alkylation", f"[SX2H:1].[CX4:2]{_LEAVING}>>[S:1][C:2]"),
    ("N-Acylation", f"{_NH}.{_ACYL}>>[#7:1][C:2]=[O:3]"),
    ("O-Acylation", f"{_OH}.{_ACYL}>>[O:1][C:2]=[O:3]"),
    ("S-Acylation", f"[SX2H:1].{_ACYL}>>[S:1][C:2]=[O:3]"),
    ("Amide coupling", "[NX3;!H0;!$(NC=O);!$(N[#8]):1].[CX3:2](=[O:3])[OX2H1]>>[N:1][C:2]=[O:3]"),
    ("Ester aminolysis", "[NX3;H2,H1;!$(N[C,S,P]=[O,S,N]);!$(N-a);!$(N[#7,#8]):1].[#6:4][CX3:2](=[O:3])[OX2;!R][#6;!$(C=O)]>>[N:1][C:2](=[O:3])[#6:4]"),
    ("Esterification", f"{_OH}.[CX3:2](=[O:3])[OX2H1]>>[O:1][C:2]=[O:3]"),
    ("Transesterification", "[OX2H1;!$(OC=O);!$(O-a):1].[#6:4][CX3:2](=[O:3])[OX2;!R][CX4]>>[O:1][C:2](=[O:3])[#6:4]"),
    ("N-Arylation", f"{_NH}.[c:2]{_ARYL_HAL_OTF}>>[#7:1][c:2]"),
    ("O-Arylation", f"{_OH}.[c:2]{_ARYL_HAL_OTF}>>[O:1][c:2]"),
    ("S-Arylation", f"[SX2H:1].[c:2]{_ARYL_HAL_OTF}>>[S:1][c:2]"),
    ("N-Sulfonylation", f"{_NH}.[SX4:2](=[O:3])(=[O:4])Cl>>[#7:1][S:2](=[O:3])=[O:4]"),
    ("O-Sulfonylation", f"{_OH}.[SX4:2](=[O:3])(=[O:4])Cl>>[O:1][S:2](=[O:3])=[O:4]"),
    ("Reductive amination", "[NX3;!H0;!$(NC=O):1].[CX3;!$(C[#7,#8,#16]):2]=[OX1]>>[N:1][C:2]"),
    ("Imine or oxime condensation", "[NX3;H2;!$(N[C,S,P]=[O,S,N]):1].[CX3;!$(C([#7,#8])[#7,#8]);!$([CX3](=O)[OX2,NX3,Cl]):2]=[OX1]>>[N:1]=[C:2]"),
    ("Suzuki cross-coupling", f"[c,CX3;!$(C=O):1]{_COUPLE_LG}.[c,CX3;!$(C=O):2][BX3]>>[*:1][*:2]"),
    ("Boron homocoupling", "[c,CX3;!$(C=O):1][BX3].[c,CX3;!$(C=O):2][BX3]>>[*:1][*:2]"),
    ("Halide homocoupling", f"[c,CX3;!$(C=O):1]{_COUPLE_LG}.[c,CX3;!$(C=O):2]{_COUPLE_LG}>>[*:1][*:2]"),
    ("Sonogashira coupling", f"[c,CX3;!$(C=O):1]{_COUPLE_LG}.[CX2H1:2]#[CX2:3]>>[*:1][C:2]#[C:3]"),
    ("Heck linear coupling", f"[c,CX3;!$(C=O):1]{_COUPLE_LG}.[CH2:2]=[CH1:3][#6:4]>>[*:1]/[CH:2]=[CH:3]/[#6:4]"),
    ("Heck branched coupling", f"[c,CX3;!$(C=O):1]{_COUPLE_LG}.[CH2:2]=[CH1:3][#6:4]>>[CH2:2]=[C:3]([*:1])[#6:4]"),
    ("Alkyne homocoupling", "[CX2H1:1]#[CX2:2].[CX2H1:3]#[CX2:4]>>[C:2]#[C:1][C:3]#[C:4]"),
    ("Disulfide oxidation", "[#6:1][SX2H1:2].[#6:3][SX2H1:4]>>[#6:1][S:2][S:4][#6:3]"),
    ("Ether dehydration", "[CX4:1][OX2H1:2].[CX4:3][OX2H1]>>[C:1][O:2][C:3]"),
    ("Conjugate addition", f"{_NH}.[CX3;!$(C[#7,#8]):2]=[CX3:3][$(C=O),$(C#N),$(S=O):4]>>[#7:1][C:2][C:3][*:4]"),
    ("S-Michael conjugate addition", "[SX2H:1].[CX3;!$(C[#7,#8]):2]=[CX3:3][$(C=O),$(C#N),$(S=O):4]>>[S:1][C:2][C:3][*:4]"),
    ("O-Michael conjugate addition", f"{_OH}.[CX3;!$(C[#7,#8]):2]=[CX3:3][$(C=O),$(C#N),$(S=O):4]>>[O:1][C:2][C:3][*:4]"),
    ("Urea formation", f"{_NH}.[N:2]=[C:3]=[O,S:4]>>[#7:1][C:3](=[*:4])[N:2]"),
    ("Carbamate from isocyanate", f"{_OH}.[N:2]=[C:3]=[O,S:4]>>[O:1][C:3](=[*:4])[N:2]"),
    ("Isocyanate urea dimer", "[#6:1][NX2:2]=C=O.[#6:3][NX2:4]=C=O>>[#6:1][NH:2]C(=O)[NH:4][#6:3]"),
    ("Azoxy dimer from nitro reduction", "[c:1][N+](=O)[O-].[c:2][N+](=O)[O-]>>[c:1][N+]([O-])=N[c:2]"),
    ("Azo dimer from nitro reduction", "[c:1][N+](=O)[O-].[c:2][N+](=O)[O-]>>[c:1]/N=N/[c:2]"),
    ("Phosphorylation", f"{_OH}.[PX4:2](=[O:3])[Cl,$(Oc1c(F)c(F)c(F)c(F)c1F),$(Oc1ccc(cc1)[N+](=O)[O-])]>>[O:1][P:2]=[O:3]"),
    ("Amine quaternisation", f"{BASIC_NITROGEN[:-1]}:1].[CX4;H3,H2:2]{_LEAVING}>>[*+:1][C:2]"),
    ("Enolate C-alkylation", f"[CH2,CH1;!$(C([#7,#8])[#7,#8]);$(C[$([CX3]=O),$(C#N),$(S(=O)=O)]):1].[CX4:2]{_LEAVING}>>[C:1][C:2]"),
    ("Enol O-alkylation", f"[CH2,CH1;!$(C([#7,#8])[#7,#8]):1][CX3;!$(C([#7,#8])):2](=[O:3])[#6:4].[CX4:5]{_LEAVING}>>[C:1]=[C:2]([#6:4])[O:3][C:5]"),
    ("Enol O-acylation", f"[CH2,CH1;!$(C([#7,#8])[#7,#8]):1][CX3;!$(C([#7,#8])):2](=[O:3])[#6:4].{_ACYL5}>>[C:1]=[C:2]([#6:4])[O:3][C:5]=[O:6]"),
    ("Claisen condensation", "[CH3,CH2;!$(C(C=O)C=O):2]([CX3:3](=[O:4])[OX2:8][CX4:9]).[#6:5][CX3:6](=[O:7])[OX2;!R][CX4]>>[C:2]([C:3](=[O:4])[O:8][C:9])[C:6](=[O:7])[#6:5]"),
    ("Crossed Claisen condensation", "[CH3,CH2;!$(C(C=O)C=O):2]([CX3;!$(C([#7,#8])):3](=[O:4])[#6:8]).[#6:5][CX3:6](=[O:7])[OX2;!R][CX4]>>[C:2]([C:3](=[O:4])[#6:8])[C:6](=[O:7])[#6:5]"),
    ("Aldol condensation", "[#6:1][CX3;!$(C([#7,#8,#9,#16,#17,#35,#53])):2](=[O:3]).[CH3,CH2;!$(C(C=O)C=O):4][CX3;!$(C([#7,#8]));!$(C(=O)[CH2]C=O);!$(C(=O)C=C[OX2H1]):5]=[O:6]>>[#6:1][C:2]=[C:4][C:5]=[O:6]"),
]
# Halogenation by a drawn halogen source ([X] stands for its halogen), applied to one structure.
HALOGENATIONS = [
    ("Aryl halogenation", "[cH:1]>>[c:1][X]"),
    ("Alpha halogenation", "[CX4;!H0:1][CX3:2]=[O:3]>>[C:1]([X])[C:2]=[O:3]"),
    ("Benzylic halogenation", "[c:1][CX4;!H0:2]>>[c:1][C:2][X]"),
]
MOST_PER_MATCH = 40    # products taken from one rule on one pair of species
MOST_REPEATS_TICKED = 12   # a scheme whose own step gives more than this is listed unticked: too many to rank
MOST_WIDER = 40            # less likely structures listed for one scheme; large, many-site molecules give hundreds



def template_side_products(smiles_list, templates=SIDE_REACTIONS) -> list[dict]:
    """Apply each side-reaction template to each structure; return the new valid structures, then what leaves in
    those steps (`_released`: the alcohol of a hydrolysed ester), each marked ``released`` and named by `_co_product`."""
    from rdkit import Chem
    from rdkit.Chem import AllChem

    seen = {Chem.MolToSmiles(Chem.MolFromSmiles(smiles)) for smiles in smiles_list}
    found, released = [], []
    for smiles in smiles_list:
        molecule = Chem.MolFromSmiles(smiles)
        for name, smarts, reason, promoted_by in templates:
            for products in AllChem.ReactionFromSmarts(smarts).RunReactants((molecule,)):
                for product in products:
                    try:
                        Chem.SanitizeMol(product)
                    except Exception:   # the template does not make sense on this structure
                        continue
                    canonical = Chem.MolToSmiles(product)
                    if canonical not in seen and product.GetNumHeavyAtoms() >= SMALLEST_FRAGMENT:
                        seen.add(canonical)
                        found.append({"smiles": canonical, "name": name + " product", "template": name,   # `reaction_checklist` tells same-named ones apart
                                      "parent": smiles, "reason": reason, "promoted_by": promoted_by})
            released += [{**_co_product(piece, name, reason), "template": name, "parent": smiles, "promoted_by": promoted_by, "released": True}
                         for piece in _released(smarts, [molecule])]
    return found + [entry for entry in released if entry["smiles"] not in seen and not seen.add(entry["smiles"])]


def _organic_parts(smiles: str) -> list:
    """The neutral organic molecules of a drawn species: salts split; counter-ions, metals and carbonate dropped."""
    from rdkit import Chem
    from rdkit.Chem.MolStandardize import rdMolStandardize

    molecule = Chem.MolFromSmiles(smiles)
    return [rdMolStandardize.Uncharger().uncharge(part) for part in Chem.GetMolFrags(molecule, asMols=True)
            if part.HasSubstructMatch(Chem.MolFromSmarts("[#6;$([#6][#6]),!H0]"))]   # a carbon bearing carbon or hydrogen


@lru_cache(maxsize=None)
def _rule(smarts: str):
    from rdkit.Chem import AllChem
    return AllChem.ReactionFromSmarts(smarts)


def _apply(smarts: str, molecules) -> list[str]:
    """Canonical SMILES of the valid molecules one rule makes from these reactants, large enough to see by NMR."""
    from rdkit import Chem

    made = []
    for outcome in _rule(smarts).RunReactants(tuple(molecules), maxProducts=MOST_PER_MATCH):
        for product in outcome:
            try:
                Chem.SanitizeMol(product)
            except Exception:   # the rule does not make sense on this structure
                continue
            canonical = Chem.MolToSmiles(product)
            if product.GetNumHeavyAtoms() >= SMALLEST_FRAGMENT and canonical not in made:
                made.append(canonical)
    return made


def _released(smarts: str, molecules) -> list[str]:
    """Canonical SMILES of what leaves when one rule acts on these reactants: the co-products of the step.

    Worked out from the atoms the products lost, not from a table. A product of the rule too small to be listed
    (`SMALLEST_FRAGMENT`: the alcohol of an ester) is one; so is each piece of a reactant that no product holds, with
    hydrogen where it was bonded, or OH when it was bonded through an acyl carbon, silicon, phosphorus or sulfur (the
    acid of an N-acyl group, a silanol, a sulfonic acid), or =O when the cut bond was a double bond at carbon. A
    carbonic or carbamic acid made this way loses CO2 (tert-butanol from a Boc group). Left out: a piece without
    carbon or with one heavy atom (water, N2, HX, ammonia, methane), the gases of `NOT_A_COMPOUND`, and a piece with
    boron, whose fate `REAGENT_FATES` gives.
    """
    from rdkit import Chem

    molecules = tuple(molecules)
    pieces = []
    for outcome in _rule(smarts).RunReactants(molecules, maxProducts=MOST_PER_MATCH):
        kept = {(atom.GetPropsAsDict().get("react_idx", 0), atom.GetPropsAsDict()["react_atom_idx"])
                for product in outcome for atom in product.GetAtoms() if atom.HasProp("react_atom_idx")}
        made = []
        for product in outcome:
            try:
                Chem.SanitizeMol(product)
            except Exception:   # the rule does not make sense on this structure: it releases nothing either
                made = None
                break
            made += [part for part in Chem.GetMolFrags(product, asMols=True) if part.GetNumHeavyAtoms() < SMALLEST_FRAGMENT]
        if made is None:
            continue
        for number, molecule in enumerate(molecules):
            lost = {atom.GetIdx() for atom in molecule.GetAtoms() if (number, atom.GetIdx()) not in kept}
            if not lost or len(lost) == molecule.GetNumAtoms():
                continue
            work, whole = Chem.RWMol(molecule), True
            for bond in molecule.GetBonds():
                ends = (bond.GetBeginAtom(), bond.GetEndAtom())
                if (ends[0].GetIdx() in lost) == (ends[1].GetIdx() in lost):
                    continue
                atom = ends[0] if ends[0].GetIdx() in lost else ends[1]
                double = bond.GetBondType() == Chem.BondType.DOUBLE
                acyl = atom.GetAtomicNum() == 6 and any(other.GetBondType() == Chem.BondType.DOUBLE and other.GetOtherAtom(atom).GetAtomicNum() in (7, 8, 16)
                                                        for other in atom.GetBonds())
                if bond.GetIsAromatic() or (double and atom.GetAtomicNum() != 6):
                    whole = False   # a ring cut open, or a cut the rule does not explain
                elif double or acyl or atom.GetSymbol() in ("Si", "P", "S"):
                    work.AddBond(atom.GetIdx(), work.AddAtom(Chem.Atom(8)), Chem.BondType.DOUBLE if double else Chem.BondType.SINGLE)
            if not whole:
                continue
            for index in sorted(set(range(molecule.GetNumAtoms())) - lost, reverse=True):
                work.RemoveAtom(index)
            try:
                Chem.SanitizeMol(work)
            except Exception:
                continue
            made += Chem.GetMolFrags(work.GetMol(), asMols=True)
        for part in made:
            for smiles in _apply_all("[*:1][O,N:2]C(=O)[OX2H1]>>[*:1][*:2]", part) or [Chem.MolToSmiles(part)]:
                piece = Chem.MolFromSmiles(smiles)
                elements = {atom.GetSymbol() for atom in piece.GetAtoms()}
                if "C" in elements and "B" not in elements and piece.GetNumHeavyAtoms() > 1 and smiles not in NOT_A_COMPOUND and smiles not in pieces:
                    pieces.append(smiles)
    return pieces


def _apply_all(smarts: str, molecule) -> list[str]:
    """`_apply` for one reactant without its size limit: every valid product, as canonical SMILES."""
    from rdkit import Chem

    made = []
    for outcome in _rule(smarts).RunReactants((molecule,)):
        try:
            Chem.SanitizeMol(outcome[0])
        except Exception:
            continue
        made.append(Chem.MolToSmiles(outcome[0]))
    return made


def _co_product(smiles: str, step: str, reason: str) -> dict:
    """A released molecule as a checklist entry: named from the tables when they know it, and saying which step releases it."""
    from .common_impurities import name_of

    known = name_of(smiles) or table_name(smiles)
    return {"smiles": smiles, "name": known[:1].upper() + known[1:] if known else f"Co-product of: {step}", "role": "Co-product of a step",
            "reason": f"What leaves in this step: {step} ({reason.rstrip('.')}). Listed whatever its size."}


def reagent_byproducts(reagents) -> list[dict]:
    """What the drawn reagents turn into (ureas, phosphine oxides, succinimide, imidazole, ...)."""
    found = {}
    for part in (part for smiles in reagents for part in _organic_parts(smiles)):
        for name, smarts, reason in REAGENT_FATES:
            made = _apply_all(smarts, part) if name == "Imidazole from CDI" else _apply(smarts, [part])
            for smiles in made:
                found.setdefault(smiles, {"smiles": smiles, "name": name, "reason": reason})
    return list(found.values())


def reacting_reagents(reaction: dict) -> list[str]:
    """The species besides reactants and products that the rules react, as SMILES: the drawn reagents and solvents
    without those that hold a transition metal (a catalyst is listed, not reacted: its ligands are not free
    molecules), then the alcohols and ketones the conditions or work-up name (``WORKUP_SPECIES``)."""
    from rdkit import Chem

    kept = []
    for smiles in reaction.get("reagents", []):
        whole = Chem.MolFromSmiles(smiles)
        if whole is None or not any(atom.GetAtomicNum() in _TRANSITION for atom in whole.GetAtoms()):
            kept.append(smiles)
    text = " ".join(str(reaction.get(key) or "") for key in ("conditions", "workup")).lower()
    hydride = bool(text) and bool(named_conditions(reaction)["hydride"])
    for words, smiles, reduced in WORKUP_SPECIES if text else ():
        if re.search("(?<![a-z0-9])(?:" + "|".join(map(re.escape, words)) + ")(?![a-z0-9])", text):
            kept += [smiles, reduced] if reduced and hydride else [smiles]
    return list(dict.fromkeys(kept))


def aromatized(molecule) -> list[tuple]:
    """(SMILES, whether a hydrogen left nitrogen) of each aromatic compound this one gives by losing H2 from one ring.

    The ring has five or six members, all unsaturated but two that each carry a hydrogen; in a five-membered ring a
    third saturated N, O or S stays and gives its lone pair (indoline to indole). A ring with a double bond to an atom
    outside it (a lactam, a quinone) is left alone: it cannot become aromatic by losing H2.
    """
    from rdkit import Chem

    made = {}
    for ring in molecule.GetRingInfo().AtomRings():
        atoms = [molecule.GetAtomWithIdx(index) for index in ring]
        if len(ring) not in (5, 6) or all(atom.GetIsAromatic() for atom in atoms):
            continue
        double = [[bond for bond in atom.GetBonds() if bond.GetBondTypeAsDouble() == 2] for atom in atoms]
        if any(bond.GetOtherAtomIdx(atom.GetIdx()) not in ring for atom, bonds in zip(atoms, double) for bond in bonds):
            continue
        saturated = [atom.GetIdx() for atom, bonds in zip(atoms, double) if not bonds and not atom.GetIsAromatic()]
        stays = [index for index in saturated if molecule.GetAtomWithIdx(index).GetAtomicNum() in (7, 8, 16)] if len(ring) == 5 else []
        for kept in [None, *stays]:
            leaving = [index for index in saturated if index != kept]
            if len(leaving) != 2 or not all(molecule.GetAtomWithIdx(index).GetTotalNumHs() for index in leaving):
                continue
            ringed = Chem.RWMol(Chem.AddHs(molecule))
            for index in leaving:
                hydrogen = next(atom.GetIdx() for atom in ringed.GetAtomWithIdx(index).GetNeighbors() if atom.GetAtomicNum() == 1)
                ringed.RemoveBond(index, hydrogen)
                ringed.GetAtomWithIdx(hydrogen).SetAtomicNum(0)   # marked, removed below: indices stay valid meanwhile
            for position, index in enumerate(ring):
                bond = ringed.GetBondBetweenAtoms(index, ring[(position + 1) % len(ring)])
                bond.SetBondType(Chem.BondType.AROMATIC)
                bond.SetIsAromatic(True)
                ringed.GetAtomWithIdx(index).SetIsAromatic(True)
            for index in sorted((atom.GetIdx() for atom in ringed.GetAtoms() if atom.GetAtomicNum() == 0), reverse=True):
                ringed.RemoveAtom(index)
            try:
                plain = Chem.RemoveHs(ringed.GetMol())
                Chem.SanitizeMol(plain)
                again = Chem.MolFromSmiles(Chem.MolToSmiles(plain))   # a drawing RDKit reads back is a real aromatic ring
            except Exception:   # the ring cannot be aromatic with these atoms
                continue
            if again is not None and len(Chem.GetMolFrags(again)) == 1:
                from_nitrogen = any(molecule.GetAtomWithIdx(index).GetAtomicNum() == 7 for index in leaving)
                made[Chem.MolToSmiles(again)] = made.get(Chem.MolToSmiles(again), False) or from_nitrogen
    return list(made.items())


def prototropic_tautomers(molecule, limit: int = 4) -> list:
    """Up to ``limit`` prototropic tautomers of ``molecule`` (itself first), prioritising ring-NH and lactam-lactim shifts."""
    from rdkit import Chem
    from rdkit.Chem.MolStandardize import rdMolStandardize

    if molecule is None:
        return []
    # Only enumerate when the molecule carries a heteroatom-H or C=O/C=N that can tautomerise, and skip huge macrocycles.
    if molecule.GetNumHeavyAtoms() > 65 or not any(atom.GetAtomicNum() in (7, 8, 16) for atom in molecule.GetAtoms()):
        return [molecule]
    base = Chem.MolToSmiles(molecule)
    try:
        enumerator = rdMolStandardize.TautomerEnumerator()
        enumerator.SetMaxTautomers(16)
        enumerator.SetMaxTransforms(16)
        raw = list(enumerator.Enumerate(molecule))
    except Exception:
        return [molecule]
    seen, others = {base}, []
    base_arom = sum(1 for a in molecule.GetAtoms() if a.GetIsAromatic())
    base_c_hs = [a.GetTotalNumHs() for a in molecule.GetAtoms() if a.GetAtomicNum() == 6]
    imidic = Chem.MolFromSmarts("[NX2;!R]=[CX3;!R]([OX2H1])")
    base_imidic = len(molecule.GetSubstructMatches(imidic))
    for taut in raw:
        try:
            Chem.SanitizeMol(taut)
            smi = Chem.MolToSmiles(taut)
        except Exception:
            continue
        if (smi in seen or sum(1 for a in taut.GetAtoms() if a.GetIsAromatic()) < base_arom
                or [a.GetTotalNumHs() for a in taut.GetAtoms() if a.GetAtomicNum() == 6] != base_c_hs
                or len(taut.GetSubstructMatches(imidic)) > base_imidic):
            continue
        seen.add(smi)
        # Prioritise heteroaromatic ring-NH and lactam/pyridone tautomers over pure keto-enol shifts.
        ar_nh = sum(1 for a in taut.GetAtoms() if a.GetIsAromatic() and a.GetAtomicNum() == 7 and a.GetTotalNumHs() > 0)
        others.append((-ar_nh, smi, taut))
    others.sort(key=lambda item: (item[0], item[1]))
    return [molecule] + [taut for _, _, taut in others[:max(limit - 1, 0)]]


def _nucleophile_sites(molecule) -> list[int]:
    """Symmetry-unique neutral N-H, O-H (non-acid) or S-H atom indices on ``molecule``."""
    from rdkit import Chem

    if molecule is None:
        return []
    ranks = list(Chem.CanonicalRankAtoms(molecule, breakTies=False))
    sites, done = [], set()
    for atom in molecule.GetAtoms():
        z = atom.GetAtomicNum()
        if z not in (7, 8, 16) or atom.GetFormalCharge() != 0 or atom.GetTotalNumHs() < 1:
            continue
        if z == 7 and any(b.GetBondTypeAsDouble() == 2 and b.GetOtherAtom(atom).GetAtomicNum() != 6 for b in atom.GetBonds()):
            continue
        if z == 8 and any(n.GetAtomicNum() == 6 and any(b.GetBondTypeAsDouble() == 2 and b.GetOtherAtom(n).GetAtomicNum() == 8 for b in n.GetBonds()) for n in atom.GetNeighbors()):
            continue
        if ranks[atom.GetIdx()] not in done:
            done.add(ranks[atom.GetIdx()])
            sites.append(atom.GetIdx())
    return sites


def ring_openings(molecule, nucleophiles=(), water: bool = True, halides=()) -> list[dict]:
    """Open 3-membered epoxides/aziridines, 4-7-membered lactones, and 5-6-membered cyclic anhydrides into one connected molecule."""
    from rdkit import Chem

    if molecule is None:
        return []
    rings = molecule.GetRingInfo().AtomRings()
    found, seen = [], {Chem.MolToSmiles(molecule)}

    def keep(work, name, reason, role="Less likely side product", own_partner=None):
        try:
            mol = work.GetMol()
            Chem.SanitizeMol(mol)
            if len(Chem.GetMolFrags(mol)) != 1 or mol.GetNumHeavyAtoms() < SMALLEST_FRAGMENT:
                return
            smi = Chem.MolToSmiles(mol)
        except Exception:
            return
        if smi not in seen:
            seen.add(smi)
            found.append({"smiles": smi, "name": name, "reason": reason, "role": role, "partner": own_partner})

    def attach_nuc(base_mol, target_idx, cut_a, cut_b, nuc_mol, nuc_idx):
        offset = base_mol.GetNumAtoms()
        work = Chem.RWMol(Chem.CombineMols(base_mol, nuc_mol))
        work.RemoveBond(cut_a, cut_b)
        nuc_atom = work.GetAtomWithIdx(offset + nuc_idx)
        if nuc_atom.GetNumExplicitHs():
            nuc_atom.SetNumExplicitHs(nuc_atom.GetNumExplicitHs() - 1)
        work.AddBond(target_idx, offset + nuc_idx, Chem.BondType.SINGLE)
        return work

    for ring in rings:
        rsize = len(ring)
        # 1. Epoxides & aziridines (3-membered ring with O or N and two sp3 carbons)
        if rsize == 3:
            atoms = [molecule.GetAtomWithIdx(i) for i in ring]
            hets = [a for a in atoms if a.GetAtomicNum() in (7, 8)]
            carbons = [a for a in atoms if a.GetAtomicNum() == 6 and not a.GetIsAromatic()]
            if len(hets) == 1 and len(carbons) == 2:
                het = hets[0].GetIdx()
                for c in carbons:
                    ci = c.GetIdx()
                    if water:
                        w = Chem.RWMol(molecule)
                        w.RemoveBond(ci, het)
                        o_idx = w.AddAtom(Chem.Atom(8))
                        w.AddBond(ci, o_idx, Chem.BondType.SINGLE)
                        keep(w, "Epoxide or aziridine hydrolysis", "Water opens a strained 3-membered ring to the 1,2-diol or 1,2-aminoalcohol.")
                    for hal in halides:
                        w = Chem.RWMol(molecule)
                        w.RemoveBond(ci, het)
                        h_idx = w.AddAtom(Chem.Atom(hal))
                        w.AddBond(ci, h_idx, Chem.BondType.SINGLE)
                        keep(w, "Halohydrin ring opening", "Halide opens a strained epoxide or aziridine ring.")
                    for nuc_mol in nucleophiles:
                        for ni in _nucleophile_sites(nuc_mol):
                            keep(attach_nuc(molecule, ci, ci, het, nuc_mol, ni), "Ring opening",
                                 "A nucleophile in the flask opens a strained epoxide or aziridine ring.", own_partner=nuc_mol)
        # 2. Lactones (4-7) & cyclic anhydrides (5-6)
        elif 4 <= rsize <= 7:
            rset = set(ring)
            for idx in ring:
                atom = molecule.GetAtomWithIdx(idx)
                if atom.GetAtomicNum() != 8 or atom.GetDegree() != 2:
                    continue
                nbs = [n for n in atom.GetNeighbors() if n.GetIdx() in rset]
                if len(nbs) != 2:
                    continue
                acyls = [n for n in nbs if n.GetAtomicNum() == 6 and any(
                    b.GetBondTypeAsDouble() == 2 and b.GetOtherAtom(n).GetAtomicNum() == 8 and b.GetOtherAtomIdx(n.GetIdx()) not in rset
                    for b in n.GetBonds())]
                if not acyls:
                    continue
                is_anhydride = len(acyls) == 2
                label = "Cyclic anhydride" if is_anhydride else "Lactone"
                for ac in acyls:
                    aci = ac.GetIdx()
                    if water:
                        w = Chem.RWMol(molecule)
                        w.RemoveBond(aci, idx)
                        o_idx = w.AddAtom(Chem.Atom(8))
                        w.AddBond(aci, o_idx, Chem.BondType.SINGLE)
                        keep(w, f"{label} hydrolysis", f"Water opens a {label.lower()} ring to the acid.")
                    for nuc_mol in nucleophiles:
                        for ni in _nucleophile_sites(nuc_mol):
                            keep(attach_nuc(molecule, aci, aci, idx, nuc_mol, ni), f"{label} ring opening",
                                 f"A nucleophile in the flask opens a {label.lower()} ring.", own_partner=nuc_mol)
    return found


def intramolecular_cyclizations(molecule) -> list[dict]:
    """5- and 6-membered intramolecular ring closures from a tethered internal N/O/S nucleophile to an acyl, alkyl-LG, or Michael center."""
    from rdkit import Chem
    from .diastereomers import buildable

    if molecule is None or molecule.GetNumHeavyAtoms() < 6 or molecule.GetNumHeavyAtoms() > 65:
        return []
    found, seen = [], {Chem.MolToSmiles(molecule)}
    # Collect internal nucleophiles (include carboxylic OH for alkyl-LG lactonization)
    nucs = []
    for atom in molecule.GetAtoms():
        z = atom.GetAtomicNum()
        if z in (7, 8, 16) and atom.GetFormalCharge() == 0 and atom.GetTotalNumHs() >= 1:
            is_acid_oh = z == 8 and any(n.GetAtomicNum() == 6 and any(b.GetBondTypeAsDouble() == 2 and b.GetOtherAtom(n).GetAtomicNum() == 8 for b in n.GetBonds()) for n in atom.GetNeighbors())
            nucs.append((atom.GetIdx(), z, is_acid_oh))
    if not nucs:
        return []

    def try_keep(work, name, reason, bridged=False):
        try:
            mol = work.GetMol()
            Chem.SanitizeMol(mol)
            frags = [p for p in Chem.GetMolFrags(mol, asMols=True) if p.GetNumHeavyAtoms() >= SMALLEST_FRAGMENT]
            if not frags:
                return
            main = max(frags, key=lambda p: p.GetNumHeavyAtoms())
            smi = Chem.MolToSmiles(main)
        except Exception:
            return
        if smi in seen:
            return
        if bridged and (main.GetNumHeavyAtoms() > 40 or not buildable(smi)):
            return
        seen.add(smi)
        found.append({"smiles": smi, "name": name, "reason": reason})

    for nu_idx, _, is_acid_oh in nucs:
        for el in molecule.GetAtoms():
            el_idx = el.GetIdx()
            if el_idx == nu_idx or el.GetAtomicNum() != 6 or molecule.GetBondBetweenAtoms(nu_idx, el_idx) is not None:
                continue
            path = Chem.rdmolops.GetShortestPath(molecule, nu_idx, el_idx)
            if len(path) not in (5, 6):
                continue
            path_bonds = [molecule.GetBondBetweenAtoms(a, b) for a, b in zip(path, path[1:])]
            if sum(1 for b in path_bonds if b.GetIsAromatic()) >= 2:
                continue
            bridged = sum(1 for b in path_bonds if b.IsInRing()) >= 2
            pset = set(path)
            # Case A: Acyl center C(=O)-LG (not for acid OH) + Intramolecular O/S-to-N acyl migration
            if not is_acid_oh and any(b.GetBondTypeAsDouble() == 2 and b.GetOtherAtom(el).GetAtomicNum() == 8 for b in el.GetBonds()):
                for nb in el.GetNeighbors():
                    ni = nb.GetIdx()
                    bond = molecule.GetBondBetweenAtoms(el_idx, ni)
                    if bond.GetBondType() != Chem.BondType.SINGLE or bond.IsInRing():
                        continue
                    if ni in pset:
                        # O/S-to-N acyl migration: tether passes through ester/thioester O or S
                        if molecule.GetAtomWithIdx(nu_idx).GetAtomicNum() == 7 and nb.GetAtomicNum() in (8, 16):
                            w = Chem.RWMol(molecule)
                            w.RemoveBond(el_idx, ni)
                            nu_a = w.GetAtomWithIdx(nu_idx)
                            if nu_a.GetNumExplicitHs():
                                nu_a.SetNumExplicitHs(nu_a.GetNumExplicitHs() - 1)
                            w.AddBond(nu_idx, el_idx, Chem.BondType.SINGLE)
                            try_keep(w, "Intramolecular O/S-to-N acyl migration",
                                     "A nearby amine nitrogen takes the acyl group from an internal ester or thioester via a 5- or 6-membered intermediate.", bridged)
                        continue
                    if nb.GetAtomicNum() in (8, 17, 35):
                        w = Chem.RWMol(molecule)
                        w.RemoveBond(el_idx, ni)
                        nu_a = w.GetAtomWithIdx(nu_idx)
                        if nu_a.GetNumExplicitHs():
                            nu_a.SetNumExplicitHs(nu_a.GetNumExplicitHs() - 1)
                        w.AddBond(nu_idx, el_idx, Chem.BondType.SINGLE)
                        try_keep(w, "Intramolecular cyclisation", "A tethered nucleophile closes onto an internal acyl group to form a 5- or 6-membered ring.", bridged)
            # Case B: Alkyl leaving group CX4-Cl/Br/I or sulfonate, or Case C: 3-membered epoxide/aziridine opening
            elif not el.GetIsAromatic() and el.GetHybridization() == Chem.HybridizationType.SP3:
                for nb in el.GetNeighbors():
                    ni = nb.GetIdx()
                    if ni in pset:
                        continue
                    bond = molecule.GetBondBetweenAtoms(el_idx, ni)
                    if bond.GetBondType() != Chem.BondType.SINGLE:
                        continue
                    if bond.IsInRing():
                        # Case C: 3-membered epoxide/aziridine carbon
                        if nb.GetAtomicNum() in (7, 8) and any(len(r) == 3 and el_idx in r and ni in r for r in molecule.GetRingInfo().AtomRings()):
                            w = Chem.RWMol(molecule)
                            w.RemoveBond(el_idx, ni)
                            nu_a = w.GetAtomWithIdx(nu_idx)
                            if nu_a.GetNumExplicitHs():
                                nu_a.SetNumExplicitHs(nu_a.GetNumExplicitHs() - 1)
                            w.AddBond(nu_idx, el_idx, Chem.BondType.SINGLE)
                            try_keep(w, "Intramolecular epoxide opening", "A tethered nucleophile opens an internal epoxide or aziridine to form a 5- or 6-membered ring.", bridged)
                        continue
                    is_sulfonate = nb.GetAtomicNum() == 8 and any(nn.GetAtomicNum() == 16 for nn in nb.GetNeighbors())
                    if nb.GetAtomicNum() in (17, 35, 53) or is_sulfonate:
                        w = Chem.RWMol(molecule)
                        w.RemoveBond(el_idx, ni)
                        nu_a = w.GetAtomWithIdx(nu_idx)
                        if nu_a.GetNumExplicitHs():
                            nu_a.SetNumExplicitHs(nu_a.GetNumExplicitHs() - 1)
                        w.AddBond(nu_idx, el_idx, Chem.BondType.SINGLE)
                        try_keep(w, "Intramolecular cyclisation", "A tethered nucleophile displaces an internal leaving group to form a 5- or 6-membered ring.", bridged)
            # Case D: Intramolecular Michael conjugate addition onto C=C-EWG
            elif not el.GetIsAromatic() and el.GetHybridization() == Chem.HybridizationType.SP2:
                for bond in el.GetBonds():
                    if bond.GetBondType() != Chem.BondType.DOUBLE:
                        continue
                    alpha = bond.GetOtherAtom(el)
                    if alpha.GetAtomicNum() != 6 or alpha.GetIsAromatic():
                        continue
                    has_ewg = any(
                        (nn.GetAtomicNum() == 6 and any(b2.GetBondTypeAsDouble() in (2, 3) and b2.GetOtherAtom(nn).GetAtomicNum() in (7, 8) for b2 in nn.GetBonds()))
                        or (nn.GetAtomicNum() == 16 and any(b2.GetBondTypeAsDouble() == 2 and b2.GetOtherAtom(nn).GetAtomicNum() == 8 for b2 in nn.GetBonds()))
                        for nn in alpha.GetNeighbors() if nn.GetIdx() != el_idx
                    )
                    if has_ewg:
                        w = Chem.RWMol(molecule)
                        w.GetBondBetweenAtoms(el_idx, alpha.GetIdx()).SetBondType(Chem.BondType.SINGLE)
                        nu_a = w.GetAtomWithIdx(nu_idx)
                        if nu_a.GetNumExplicitHs():
                            nu_a.SetNumExplicitHs(nu_a.GetNumExplicitHs() - 1)
                        w.AddBond(nu_idx, el_idx, Chem.BondType.SINGLE)
                        try_keep(w, "Intramolecular Michael addition", "A tethered nucleophile adds intramolecularly to an electron-poor alkene to form a 5- or 6-membered ring.", bridged)
    return found


def _organometallic_additions(reaction: dict) -> list[dict]:
    """Single and double addition of a drawn RMgX / RLi reagent to carbonyls, esters, acyl halides, and anhydrides."""
    from rdkit import Chem

    reagents_all = [*reaction.get("reactants", []), *reaction.get("reagents", [])]
    r_groups = []
    for smi in reagents_all:
        mol = Chem.MolFromSmiles(smi or "")
        if mol is None:
            continue
        for atom in mol.GetAtoms():
            if atom.GetAtomicNum() in (3, 12):   # Li, Mg
                for nb in atom.GetNeighbors():
                    if nb.GetAtomicNum() == 6:
                        w = Chem.RWMol(mol)
                        w.RemoveBond(atom.GetIdx(), nb.GetIdx())
                        w.GetAtomWithIdx(nb.GetIdx()).SetAtomMapNum(99)
                        for frag in Chem.GetMolFrags(w.GetMol(), asMols=True, sanitizeFrags=False):
                            if any(a.GetAtomMapNum() == 99 for a in frag.GetAtoms()):
                                try:
                                    Chem.SanitizeMol(frag)
                                    r_groups.append(frag)
                                except Exception:
                                    pass
    if not r_groups:
        return []
    found, seen = [], set()

    def attach_r(base_mol, c_idx, r_mol):
        offset = base_mol.GetNumAtoms()
        work = Chem.RWMol(Chem.CombineMols(base_mol, r_mol))
        r_idx = next(a.GetIdx() for a in work.GetAtoms() if a.GetAtomMapNum() == 99 and a.GetIdx() >= offset)
        work.GetAtomWithIdx(r_idx).SetAtomMapNum(0)
        work.AddBond(c_idx, r_idx, Chem.BondType.SINGLE)
        return work

    for smi in [*reaction.get("reactants", []), *reaction.get("products", [])]:
        mol = Chem.MolFromSmiles(smi or "")
        if mol is None:
            continue
        for c in mol.GetAtoms():
            if c.GetAtomicNum() != 6:
                continue
            oxo = next((b for b in c.GetBonds() if b.GetBondTypeAsDouble() == 2 and b.GetOtherAtom(c).GetAtomicNum() == 8), None)
            if oxo is None:
                continue
            o_idx = oxo.GetOtherAtomIdx(c.GetIdx())
            lg = next((nb for nb in c.GetNeighbors() if nb.GetIdx() != o_idx and nb.GetAtomicNum() in (8, 17, 35)
                       and not mol.GetBondBetweenAtoms(c.GetIdx(), nb.GetIdx()).IsInRing()), None)
            for rg in r_groups:
                if lg is not None:
                    # 1st addition -> ketone, 2nd addition -> tertiary alcohol
                    w1 = Chem.RWMol(mol)
                    w1.RemoveBond(c.GetIdx(), lg.GetIdx())
                    w1 = attach_r(w1.GetMol(), c.GetIdx(), rg)
                    try:
                        m1 = max(Chem.GetMolFrags(w1.GetMol(), asMols=True), key=lambda p: p.GetNumHeavyAtoms())
                        Chem.SanitizeMol(m1)
                        s1 = Chem.MolToSmiles(m1)
                        if m1.GetNumHeavyAtoms() >= SMALLEST_FRAGMENT and s1 not in seen:
                            seen.add(s1)
                            found.append({"smiles": s1, "name": "Organometallic addition (ketone)", "ticked": True,
                                          "role": "Possible product of the reagent", "reason": "An organometallic reagent adds once to an ester or acyl halide."})
                    except Exception:
                        pass
                    w2 = Chem.RWMol(mol)
                    w2.RemoveBond(c.GetIdx(), lg.GetIdx())
                    w2.GetBondBetweenAtoms(c.GetIdx(), o_idx).SetBondType(Chem.BondType.SINGLE)
                    w2 = attach_r(w2.GetMol(), c.GetIdx(), rg)
                    w2 = attach_r(w2.GetMol(), c.GetIdx(), rg)
                    try:
                        m2 = max(Chem.GetMolFrags(w2.GetMol(), asMols=True), key=lambda p: p.GetNumHeavyAtoms())
                        Chem.SanitizeMol(m2)
                        s2 = Chem.MolToSmiles(m2)
                        if m2.GetNumHeavyAtoms() >= SMALLEST_FRAGMENT and s2 not in seen:
                            seen.add(s2)
                            found.append({"smiles": s2, "name": "Organometallic double addition", "ticked": True,
                                          "role": "Possible product of the reagent", "reason": "An organometallic reagent adds twice to an ester or acyl halide to give the tertiary alcohol."})
                    except Exception:
                        pass
                else:
                    w = Chem.RWMol(mol)
                    w.GetBondBetweenAtoms(c.GetIdx(), o_idx).SetBondType(Chem.BondType.SINGLE)
                    w = attach_r(w.GetMol(), c.GetIdx(), rg)
                    try:
                        m = w.GetMol()
                        Chem.SanitizeMol(m)
                        s = Chem.MolToSmiles(m)
                        if m.GetNumHeavyAtoms() >= SMALLEST_FRAGMENT and s not in seen:
                            seen.add(s)
                            found.append({"smiles": s, "name": "Organometallic addition", "ticked": True,
                                          "role": "Possible product of the reagent", "reason": "An organometallic reagent adds to an aldehyde or ketone."})
                    except Exception:
                        pass
    return found


def _steps(rules, part, partners):
    """(SMILES, name, why, ticked, role) of what these rules make of one species, alone or with each partner in turn."""
    for name, smarts, reason, ticked, role in rules:
        alone = _rule(smarts).GetNumReactantTemplates() == 1
        for group in [[part]] if alone else [pair for other in partners for pair in ((part, other), (other, part))]:
            for smiles in _apply(smarts, group):
                # Both ring fusions of a cyclobutane form; they give different spectra.
                for isomer in (other_stereoisomers(smiles) or [smiles]) if name.startswith("[2+2]") else [smiles]:
                    yield isomer, name, reason, ticked, role
        # What leaves in a ticked step. Only for a rule with one reactant: it draws the group that is cleaved, whereas
        # a rule that joins two species says nothing of what the reagent does with the atoms that go.
        for smiles in _released(smarts, [part]) if alone and ticked else ():
            entry = _co_product(smiles, name, reason)
            yield smiles, entry["name"], entry["reason"], ticked, entry["role"]


def reagent_actions(reaction: dict, named: dict | None = None) -> list[dict]:
    """What the reagents, the light and the solvent do to the species in the flask, and what follows from it.

    ``REAGENT_ACTIONS`` are applied to the reactants and products, ``FLASK_STEPS`` to every drawn species and pair
    (``reacting_reagents`` included). A rule applies when the scheme names or draws everything it needs
    (``named_conditions``). Acids and diazonium ions made this way, and drawn ones, are taken one step further
    (``ANHYDRIDE``, ``DIAZONIUM_FATES``). What leaves in a ticked step of one species is listed with it (`_released`:
    the carboxylic acid when an anilide gives its diazonium ion). The rules that start ticked are then applied once more to the ticked
    structures they made (ring nitration, then N-nitrosation of the nitro compound): at most ``MOST_SECOND_STEPS``
    such structures, unticked. Each entry has ``ticked`` and ``role``.
    """
    from rdkit import Chem

    named = named if named is not None else named_conditions(reaction)
    species = [part for key in ("reactants", "products") for smiles in reaction.get(key, []) for part in _charged_parts(smiles)]
    others = [part for smiles in reacting_reagents(reaction) for part in _charged_parts(smiles)]
    everything = list({Chem.MolToSmiles(part): part for part in species + others}.values())
    drawn = {Chem.MolToSmiles(part) for part in everything}
    substrates = {Chem.MolToSmiles(part) for part in species}
    found = {}

    def add(smiles, name, reason, ticked=True, role="Possible product of the reagent"):
        if smiles in drawn:
            return False
        if smiles not in found:
            found[smiles] = {"smiles": smiles, "name": name, "reason": reason, "ticked": ticked, "role": role}
        elif ticked and not found[smiles]["ticked"]:   # a second route that the scheme does promote
            found[smiles].update(name=name, reason=reason, ticked=True, role=role)
        return True

    actions = [(name, smarts, reason, True, "Possible product of the reagent")
               for name, needs, smarts, reason in REAGENT_ACTIONS if all(named[condition] for condition in needs)]
    steps = [(name, smarts, reason, ticked, "Possible product of the conditions")
             for name, needs, smarts, reason, ticked in FLASK_STEPS if all(named[condition] for condition in needs)]
    def flask_steps(rules, part):
        yield from _steps(rules, part, everything)
        for smiles, from_nitrogen in aromatized(part):
            promoted = from_nitrogen or bool(named["oxidant"])
            yield smiles, AROMATIZATION[0], AROMATIZATION[1] + ("" if promoted else NOT_PROMOTED), promoted, "Possible product of the conditions"

    for part in everything:
        for made in flask_steps((actions if Chem.MolToSmiles(part) in substrates else []) + steps, part):
            add(*made)
    if named.get("organometallic"):
        for item in _organometallic_additions(reaction):
            add(item["smiles"], item["name"], item["reason"], item["ticked"], item["role"])
    first = [(Chem.MolFromSmiles(entry["smiles"]), entry["name"]) for entry in found.values()
             if entry["ticked"] and entry["role"] != "Co-product of a step"]   # what leaves is listed, not taken a step further
    activated = named["nitrosating"] or named["acyl activating"]
    acid, diazonium = Chem.MolFromSmarts("[CX3](=O)[OX2H1]"), Chem.MolFromSmarts("c[N+]#N")
    for part in [part for part, _ in first] + species:
        if activated and part.HasSubstructMatch(acid):
            for smiles in _apply(ANHYDRIDE[1], [part, part]):
                add(smiles, ANHYDRIDE[0], ANHYDRIDE[2])
        if part.HasSubstructMatch(diazonium):
            for name, needs, smarts, reason in DIAZONIUM_FATES:
                ticked = bool(needs) and all(named[condition] for condition in needs)
                for smiles in _apply(smarts, [part]):
                    add(smiles, name, reason + ("" if ticked else NOT_PROMOTED), ticked)
    second = 0
    for part, origin in first:
        for smiles, name, reason, ticked, role in flask_steps([rule for rule in actions + steps if rule[3]], part):
            if ticked and role != "Co-product of a step" and second < MOST_SECOND_STEPS and smiles not in found and add(   # nor what leaves in a second step
                    smiles, name, f"{reason} Here as a second step, on the product of: {origin}. It starts unticked.", False, role):
                second += 1
    return list(found.values())


@lru_cache(maxsize=1)
def _table_names() -> dict:
    """{canonical SMILES: name} of the compounds the app ships a name for (the structure bank's name and CAS table)."""
    from .ui.workbench.name_search import named_compounds   # plain data; no window is made
    return {entry["smiles"]: entry["name"] for entry in named_compounds() if entry.get("smiles")}


def table_name(smiles: str) -> str:
    """The name the shipped table gives this exact structure, "" when it has none."""
    from rdkit import Chem
    mol = Chem.MolFromSmiles(smiles or "")
    return _table_names().get(Chem.MolToSmiles(mol), "") if mol is not None else ""


def _charged_parts(smiles: str) -> list:
    """The carbon-holding pieces of a drawn species, with their charges as drawn (an ion is predicted as an ion).

    A transition metal drawn as a bare ion beside its ligands ("[Ir+3].[c-]1ccccc1-c1ccccn1...") is one piece with
    them, the complex, without the anions that only stand beside it (hexafluorophosphate, triflate): its ligands are
    not free molecules. A complex drawn with its bonds says what is bound and is taken as drawn.
    """
    from functools import reduce
    from rdkit import Chem

    molecule = Chem.MolFromSmiles(smiles)
    if molecule is None:
        return []
    parts = Chem.GetMolFrags(molecule, asMols=True)
    organic = [part for part in parts if any(atom.GetAtomicNum() == 6 for atom in part.GetAtoms())]
    bare = [part for part in parts if part not in organic and any(atom.GetAtomicNum() in _TRANSITION for atom in part.GetAtoms())]
    if not bare or not organic:
        return organic
    spectator = Chem.MolFromSmarts(_SPECTATOR_ANION)
    bound = [part for part in organic if not part.HasSubstructMatch(spectator)]
    return [reduce(Chem.CombineMols, bare + bound)] + [part for part in organic if part not in bound]


def preformed_ion(smiles: str) -> str | None:
    """How a structure drawn with a net charge is seen in LC-MS: "M+", "M2+" or "M-" (`ions.family` reads it as
    itself, with no proton added or lost); None for a neutral structure. A checklist entry, a pool entry and the
    listed candidate carry it as ``preformed_ion``."""
    from .ions import family

    return next((ion["ion"] for ion in family(smiles) if ion["ion"][0] == "M"), None)


def component_mass(smiles: str) -> float | None:
    """The neutral mass an LC-MS component table gives this compound. A component's neutral mass is its strongest
    ion's m/z less a proton (plus one in negative mode), so a pre-formed ion stands there a proton away from its own
    mass: M+ at m/z 769.29 is the component "768.28". A neutral compound's own exact mass; None for no structure."""
    from rdkit import Chem
    from rdkit.Chem.Descriptors import ExactMolWt
    from .ions import PROTON

    mol = Chem.MolFromSmiles(smiles or "")
    if mol is None or not mol.GetNumAtoms():
        return None
    charge = Chem.GetFormalCharge(mol)
    return float(ExactMolWt(mol)) if not charge else float(ExactMolWt(mol)) / abs(charge) - PROTON * (1 if charge > 0 else -1)


@lru_cache(maxsize=1)
def catalysts() -> dict:
    """The shipped table of photocatalysts and coupling catalysts (``data/catalysts.json``): ``{"catalysts": [{"name",
    "names", "smiles", "formula", "counter_ion", "formula_weight"}]}``. ``smiles`` is the species to list: the complex
    or dye as one connected structure, without the anion that stands beside it."""
    return json.loads((Path(__file__).parent / "data" / "catalysts.json").read_text(encoding="utf-8"))


def _catalyst_key(name: str) -> str:
    return re.sub(r"[\s\[\](){}·•.,'’*+-]", "", name.lower()).removeprefix("fac")


@lru_cache(maxsize=1)
def _catalyst_names() -> dict:
    return {_catalyst_key(name): entry["smiles"] for entry in catalysts()["catalysts"] for name in (entry["name"], *entry["names"])}


def catalyst(name: str) -> str | None:
    """The structure to list for a catalyst as a conditions text names it, or None for a name the table lacks.

    "[Ir(ppy)2(dtbbpy)]PF6", "Ir(ppy)2(dtbbpy)PF6", "ir(ppy)2(dtbbpy)", "Ru(bpy)3Cl2" and "4CzIPN" are read alike:
    case, spaces, brackets and hyphens do not count, and a counter-ion or water of crystallization written after the
    name may be there or not, as may a loading ("1 mol %", "(5 mg)"). Returns SMILES of the complex ion or dye without
    its counter-ion; a cation carries its charge, so its mass is matched as M+ (`preformed_ion`).
    """
    name = re.sub(r"\(?\b\d+(?:\.\d+)?\s*(?:mol\s*%|(?:equiv|eq|mg|mmol)\b\.?)\)?", "", name or "", flags=re.IGNORECASE)
    key, names = _catalyst_key(name), _catalyst_names()
    tails = r"(?:\d*h2o|x?h2o|hydrate|pf6\d?|bf4\d?|cl\d?|br\d?|otf\d?|clo4\d?|sbf6\d?|ch2cl2|dcm)$"
    while key and key not in names and re.search(tails, key):
        key = re.sub(tails, "", key)
    return names.get(key)


def conjugate_acids(reagents) -> list[dict]:
    """Each drawn reagent base with a proton on its basic nitrogen: a base is there to take up acid. Each entry names
    the base it is a form of (``form_of``)."""
    from rdkit import Chem

    pattern, found = Chem.MolFromSmarts(BASIC_NITROGEN), {}
    for part in (part for smiles in reagents for part in _charged_parts(smiles)):
        if Chem.GetFormalCharge(part) != 0:
            continue
        for (index,) in part.GetSubstructMatches(pattern):
            ion = Chem.RWMol(part)
            atom = ion.GetAtomWithIdx(index)
            atom.SetFormalCharge(1)
            atom.SetNumExplicitHs(atom.GetTotalNumHs() + 1)
            atom.SetNoImplicit(True)
            try:
                Chem.SanitizeMol(ion)
            except Exception:   # this nitrogen cannot take a proton as drawn
                continue
            found.setdefault(Chem.MolToSmiles(ion), {"smiles": Chem.MolToSmiles(ion), "name": "Conjugate acid of the base",
                             "form_of": Chem.MolToSmiles(part),
                             "reason": "A base ends, at least in part, as its conjugate acid when the reaction releases acid."})
    return list(found.values())


def forms(compound: str, flask: dict) -> list[dict]:
    """The other forms one compound takes in this flask: ``[{"smiles", "name", "form_of", "reason"}]``.

    One compound, several sets of signals: whoever counts amounts sums a compound with its forms (``form_of`` is the
    compound's canonical SMILES). ``flask`` is the reaction record. A boronic acid gives its boroxine, and its
    four-coordinate boronate when a carboxylate is drawn or water or base is named; a pyridine or another azine its
    BF3 adduct beside a tetrafluoroborate or BF3; a primary or secondary amide its O-bound cation beside a
    nitrosating agent, triflic anhydride or BF3 (``FORMS``); a base its conjugate acid (`conjugate_acids`) when
    it is a drawn reagent or the scheme names an acid. The shift predictor has no training for boron species and
    Lewis adducts, and no table of measured shifts for them is shipped yet.
    """
    from rdkit import Chem

    named = named_conditions(flask)
    partners = [part for key in ("reactants", "products") for smiles in flask.get(key, []) for part in _charged_parts(smiles)]
    partners += [part for smiles in reacting_reagents(flask) for part in _charged_parts(smiles)]
    reagents = {Chem.MolToSmiles(part) for smiles in flask.get("reagents", []) for part in _charged_parts(smiles)}
    found = {}
    for part in _charged_parts(compound):
        parent = Chem.MolToSmiles(part)
        made = [(entry["smiles"], entry["name"], entry["reason"]) for entry in conjugate_acids([parent])
                if parent in reagents or named["acid"]]
        for name, needs, smarts, reason in FORMS:
            if needs and not any(named[condition] for condition in needs):
                continue
            count = _rule(smarts).GetNumReactantTemplates()
            groups = [[part] * count] if count != 2 else [[part, other] for other in partners]
            made += [(smiles, name, reason) for group in groups for smiles in _apply(smarts, group)]
        for smiles, name, reason in made:
            if smiles != parent:
                found.setdefault(smiles, {"smiles": smiles, "name": name, "form_of": parent, "reason": reason})
    return list(found.values())


def repeated_steps(reaction: dict) -> list[dict]:
    """Bond-forming steps between the species in the flask, beyond the one that gives the drawn product.

    A step is the reaction's own (``own`` true) when it makes a drawn product from the drawn
    reactants and reagents; it is then applied to every pair of drawn species and products, which
    gives the other sites, the second addition to the product, and dimers. What the pair that gives
    the drawn product releases in that step (`_released`: the acid of an anhydride, the sulfonic
    acid of a sulfonate) is listed too, marked ``released``. Steps that do not
    explain a product are applied the same way and marked ``own`` false. A drawn halogen source
    also halogenates the reactants and products once more.
    """
    from itertools import permutations, product as pairs
    from rdkit import Chem

    flask = [part for smiles in [*reaction.get("reactants", []), *reacting_reagents(reaction)] for part in _organic_parts(smiles)]
    products = [part for smiles in reaction.get("products", []) for part in _organic_parts(smiles)]
    drawn = {Chem.MolToSmiles(part) for part in flask + products}
    targets = {Chem.MolToSmiles(part, isomericSmiles=False) for part in products}
    flask_tauts = [t for part in flask for t in prototropic_tautomers(part, limit=4)]
    all_tauts = [t for part in flask + products for t in prototropic_tautomers(part, limit=4)]
    found = {}

    def add(smiles, name, own, **more):
        if smiles not in drawn and (smiles not in found or own and not found[smiles]["own"]):
            found[smiles] = {"smiles": smiles, "name": name, "own": own, **more}

    for name, smarts in BOND_FORMING:
        makes = [pair for pair in permutations(flask_tauts, 2) if any(
            Chem.MolToSmiles(Chem.MolFromSmiles(smiles), isomericSmiles=False) in targets for smiles in _apply(smarts, pair))]
        for pair in pairs(all_tauts, repeat=2):
            for smiles in _apply(smarts, pair):
                add(smiles, name, bool(makes))
        for smiles in (piece for pair in makes for piece in _released(smarts, pair)):   # what the drawn step itself releases
            add(smiles, name, True, released=True)
    # Bimolecular strained-ring & cyclic-anhydride/lactone openings
    for part in flask + products:
        opened = ring_openings(part, nucleophiles=flask_tauts, water=False)
        own_open = any(Chem.MolToSmiles(Chem.MolFromSmiles(item["smiles"]), isomericSmiles=False) in targets for item in opened)
        for item in opened:
            add(item["smiles"], item["name"], own_open)
    reagents = [part for smiles in reacting_reagents(reaction) for part in _organic_parts(smiles)]
    for halogen in ("Cl", "Br", "I"):
        if any(part.HasSubstructMatch(Chem.MolFromSmarts(f"[{halogen}][#7,{halogen}]")) for part in reagents):
            for name, smarts in HALOGENATIONS:
                for part in [p for smiles in reaction.get("reactants", []) for p in _organic_parts(smiles)] + products:
                    for smiles in _apply(smarts.replace("[X]", halogen), [part]):
                        add(smiles, name, True)
    return list(found.values())


def other_stereoisomers(smiles: str, limit: int = 8) -> list[str]:
    """The other diastereomers and alkene geometries of a structure, one of each mirror-image pair.

    Enantiomers give the same NMR spectrum, so only one is kept. Returns nothing when the
    structure has more than ``limit`` stereoisomers, or when its drawing leaves the stereochemistry
    open and only one distinguishable form exists.
    """
    from rdkit import Chem
    from rdkit.Chem.EnumerateStereoisomers import EnumerateStereoisomers, StereoEnumerationOptions

    def mirror(text):
        return Chem.MolToSmiles(Chem.MolFromSmiles(text.replace("@@", "!").replace("@", "@@").replace("!", "@")))

    molecule = Chem.MolFromSmiles(smiles)
    options = StereoEnumerationOptions(onlyUnassigned=False, maxIsomers=limit + 1, unique=True)
    isomers = [Chem.MolToSmiles(isomer) for isomer in EnumerateStereoisomers(molecule, options=options)]
    if len(isomers) > limit:
        return []
    drawn = Chem.MolToSmiles(molecule)
    seen, kept = {drawn, mirror(drawn)}, []
    from .diastereomers import buildable
    for isomer in isomers:
        if isomer not in seen:
            seen.update((isomer, mirror(isomer)))
            if buildable(isomer):   # a cage's bridgeheads marked the other way are no molecule
                kept.append(isomer)
    return kept if drawn in isomers or len(kept) > 1 else []


def ring_position_isomers(product: str, reactants, limit: int = 8) -> list[str]:
    """A product with the group the reaction put on an aromatic ring moved to that ring's other C-H positions.

    A group counts as put on by the reaction when the product without it, with hydrogen in its
    place, is one of the reactants: a C-H functionalisation, where the reaction chooses among
    ring positions. Groups the starting material already had, or that replace a leaving group,
    stay where they are.
    """
    from rdkit import Chem

    starts = {Chem.MolToSmiles(Chem.MolFromSmiles(smiles)) for smiles in reactants}
    molecule = Chem.MolFromSmiles(product)
    if not starts or molecule is None:
        return []
    drawn, found = Chem.MolToSmiles(molecule), []
    for bond in molecule.GetBonds():
        if bond.IsInRing() or bond.GetBondType() != Chem.BondType.SINGLE:
            continue
        for ring_atom, group_atom in ((bond.GetBeginAtom(), bond.GetEndAtom()), (bond.GetEndAtom(), bond.GetBeginAtom())):
            if not ring_atom.GetIsAromatic():
                continue
            pieces = Chem.FragmentOnBonds(molecule, [bond.GetIdx()], dummyLabels=[(0, 0)])
            atoms = next(piece for piece in Chem.GetMolFrags(pieces) if ring_atom.GetIdx() in piece)
            arene = Chem.MolFromSmiles(Chem.MolFragmentToSmiles(pieces, atomsToUse=list(atoms)).replace("*", "[H]"))
            if arene is None or Chem.MolToSmiles(arene) not in starts:
                continue
            for ring in molecule.GetRingInfo().AtomRings():
                for index in ring if ring_atom.GetIdx() in ring else ():
                    target = molecule.GetAtomWithIdx(index)
                    if index == ring_atom.GetIdx() or target.GetAtomicNum() != 6 or not target.GetTotalNumHs():
                        continue
                    moved = Chem.RWMol(molecule)
                    moved.RemoveBond(ring_atom.GetIdx(), group_atom.GetIdx())
                    moved.AddBond(index, group_atom.GetIdx(), Chem.BondType.SINGLE)
                    try:
                        Chem.SanitizeMol(moved)
                    except Exception:   # the group cannot sit there
                        continue
                    isomer = Chem.MolToSmiles(moved)
                    if isomer != drawn and isomer not in found:
                        found.append(isomer)
    return found[:limit]


# A condition that holds only when every one of several is named: a peroxide makes radicals with a redox metal
# beside it, and neither does alone.
TOGETHER = {"peroxide with a redox metal": ("peroxide", "redox metal")}


def named_conditions(reaction: dict) -> dict:
    """What the scheme says that promotes side reactions: {condition: [words found, 'a drawn reagent']}, for each of
    ``CONDITIONS`` and of ``TOGETHER``."""
    import re
    from rdkit import Chem

    text = " ".join(str(reaction.get(key) or "") for key in ("conditions", "workup")).lower()
    reagents = [Chem.MolFromSmiles(smiles) for smiles in reaction.get("reagents", [])]
    all_drawn = reagents + [Chem.MolFromSmiles(smiles) for key in ("reactants", "products") for smiles in reaction.get(key, [])]
    named = {}
    for condition, (words, smarts) in CONDITIONS.items():
        pattern = Chem.MolFromSmarts(smarts)
        hits = sorted(set(re.findall("(?<![a-z0-9])(?:" + "|".join(words) + ")(?![a-z0-9])", text)))
        pool_mols = all_drawn if condition == "tert-butyl source" else reagents
        if any(mol is not None and mol.HasSubstructMatch(pattern) for mol in pool_mols):
            hits.append("a drawn reagent")
        named[condition] = hits
    for condition, parts in TOGETHER.items():
        named[condition] = [hit for part in parts for hit in named[part]] if all(named[part] for part in parts) else []
    return named


def mass_matches(smiles: str, observed_mz, *, tolerance_da: float = 0.3, polarity=None, neutral=False) -> list[dict]:
    """Observed m/z values that fit an ion of this structure (``ions.family``: adducts, dimers, in-source losses).

    The default tolerance suits unit-resolution LC-MS; pass about 0.005 for accurate-mass data.
    A match supports the molecular formula only: isomers share it. ``polarity`` "+" or "-" keeps the
    ions of that mode; None tries both, which lets more masses fit by chance. ``neutral``: the masses were typed,
    not read from a run, so each is also tried as the molecule's own mass.
    """
    from .ions import matches
    return matches(smiles, observed_mz, tolerance_da=tolerance_da, polarity=polarity, neutral=neutral)


def reaction_checklist(reaction: dict, observed_mz=(), mz_tolerance_da: float = 0.3, polarity=None, peaks=()) -> dict:
    """Structures worth considering for this scheme.

    With observed LC-MS masses, an entry whose mass fits one starts ticked and says so. With the ``peaks`` of a run
    (``lcms.interpret``) it is ticked when its mass counts as seen there (``lcms.combine``: an ion of its family has a
    real peak in its extracted-ion trace). A missing mass unticks nothing: not every compound ionizes.
    """
    from collections import Counter
    from rdkit import Chem
    from rdkit.Chem import rdMolDescriptors
    from .common_impurities import name_of

    items = {}
    warnings = []

    def drawn_name(structure, role, index, formula):
        """A drawn compound's name: the one the table of solvents and residues or the shipped name and CAS table
        gives it, else its formula for a reagent or solvent (a chemist reads "C9H11NO2" sooner than "Unreacted
        reagent 1"), else its place in the scheme with its whole formula ("Product 1 (C10H10O2)", as the window
        names a pasted structure; "Intended product 1 (C10H1..." was cut short in narrow places)."""
        known = name_of(structure) or table_name(structure)
        if known:
            return known[:1].upper() + known[1:]
        if role in ("Unreacted reagent", "Reaction solvent") and formula:
            return formula
        place = "Product" if role == "Intended product" else role
        return f"{place} {index} ({formula})" if formula else f"{place} {index}"

    def add(smiles, name, role, reason, reference=None, suggested=True, **more):
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            raise ValueError(f"Invalid structure in {role}: {smiles}")
        canonical = Chem.MolToSmiles(mol, isomericSmiles=True)
        if canonical in items:
            return
        ion = preformed_ion(canonical)
        items[canonical] = {"smiles": canonical, "name": name, "role": role, "reason": reason, "reference": reference,
                            "suggested": suggested, **more, **({"preformed_ion": ion} if ion else {})}

    for key, role in (("reactants", "Starting material"), ("products", "Intended product"),
                      ("solvents", "Reaction solvent"), ("reagents", "Unreacted reagent")):   # a solvent is among the reagents too: listed once, as the solvent
        for index, smiles in enumerate(reaction.get(key) or [], 1):
            whole = Chem.MolFromSmiles(smiles)
            if whole is not None and len(Chem.GetMolFrags(whole)) > 1:
                # A salt drawn as two pieces: each carbon-holding ion is listed by itself, since a shift predictor
                # takes one connected species; a piece without carbon gives no 1H or 13C signal. A metal ion drawn
                # beside its ligands stays one entry with them (`_charged_parts`).
                pieces = _charged_parts(smiles)
                if not pieces:
                    warnings.append(f"{role} {index} ({rdMolDescriptors.CalcMolFormula(whole)}) holds no carbon, so it "
                                    "gives no ¹H or ¹³C signal and is not listed.")
                for piece in pieces:
                    add(Chem.MolToSmiles(piece), drawn_name(Chem.MolToSmiles(piece), role, index, rdMolDescriptors.CalcMolFormula(piece)),
                        role, f"Supplied in the reaction scheme as {key}, drawn as a salt; this is its carbon-holding ion.")
                continue
            formula = rdMolDescriptors.CalcMolFormula(whole) if whole else ""
            add(smiles, drawn_name(smiles, role, index, formula), role, f"Supplied in the reaction scheme as {key}.")

    carbonyl = Chem.MolFromSmarts("[$([CX3H1](=O)[#6]),$([CH2]=O),$([CX3](=O)([#6])[#6])]")
    has_carbonyl = any(Chem.MolFromSmiles(s).HasSubstructMatch(carbonyl)
                       for s in reaction.get("reactants", []))
    wittig = False
    if has_carbonyl:
        for smiles in reaction.get("reagents", []):
            mol = Chem.MolFromSmiles(smiles)
            for phosphorus in mol.GetAtoms():
                if phosphorus.GetAtomicNum() != 15 or phosphorus.GetDegree() != 4:
                    continue
                # Conventional P=C ylides, or their P+–C- resonance form. Other
                # phosphorus reagents are deliberately not classified as Wittig.
                ylide_bonds = [b for b in phosphorus.GetBonds()
                    if b.GetOtherAtom(phosphorus).GetAtomicNum() == 6 and (
                        b.GetBondType() == Chem.BondType.DOUBLE or (
                            phosphorus.GetFormalCharge() == 1 and
                            b.GetOtherAtom(phosphorus).GetFormalCharge() == -1))]
                if len(ylide_bonds) != 1:
                    continue
                bond = ylide_bonds[0]
                carbon = bond.GetOtherAtom(phosphorus)
                if bond.IsInRing():
                    continue
                if Chem.MolToSmiles(mol, isomericSmiles=True) in items:   # a reagent drawn as a salt is listed by its ions
                    items[Chem.MolToSmiles(mol, isomericSmiles=True)]["name"] = "Wittig reagent (unreacted)"
                fragment = Chem.RWMol(mol)
                fragment.RemoveBond(phosphorus.GetIdx(), carbon.GetIdx())
                fragment.GetAtomWithIdx(phosphorus.GetIdx()).SetFormalCharge(0)
                oxygen = fragment.AddAtom(Chem.Atom(8))
                fragment.AddBond(phosphorus.GetIdx(), oxygen, Chem.BondType.DOUBLE)
                # The disconnected ylide carbon fragment is not a proposed
                # molecule: keep only the actual phosphorus-containing oxide.
                for piece in Chem.GetMolFrags(fragment.GetMol(), asMols=True, sanitizeFrags=False):
                    if not any(a.GetAtomicNum() == 15 for a in piece.GetAtoms()):
                        continue
                    Chem.SanitizeMol(piece)
                    oxide = Chem.MolToSmiles(piece, isomericSmiles=True)
                    is_triphenyl = oxide == Chem.MolToSmiles(Chem.MolFromSmiles(
                        "O=P(c1ccccc1)(c1ccccc1)c1ccccc1"))
                    add(oxide, "Triphenylphosphine oxide" if is_triphenyl else "Phosphine oxide",
                        "Wittig byproduct", "Stoichiometric oxide of the supplied Wittig reagent; "
                        "retention after workup must be checked against the spectrum.", WITTIG_REFERENCE)
                    wittig = True
    # Isomers of each product. They start unticked, except the E/Z partner of a Wittig alkene, which usually forms.
    for index, smiles in enumerate(reaction.get("products", []), 1):
        mol = Chem.MolFromSmiles(smiles)
        alkene = (wittig and not any(a.GetChiralTag() != Chem.ChiralType.CHI_UNSPECIFIED for a in mol.GetAtoms())
                  and sum(b.GetBondType() == Chem.BondType.DOUBLE and not b.IsInRing()
                          and all(a.GetAtomicNum() == 6 for a in (b.GetBeginAtom(), b.GetEndAtom()))
                          for b in mol.GetBonds()) == 1)
        for isomer in other_stereoisomers(smiles):
            add(isomer, "Alternative alkene geometry" if alkene else f"Stereoisomer of product {index}", "Possible stereoisomer",
                "E/Z alternative of a supplied Wittig alkene; this is a hypothesis, not an observed component." if alkene else
                "Another diastereomer or alkene geometry of a drawn product. Mirror images are left out: they give the same "
                "NMR spectrum. It starts unticked.", suggested=alkene)
        for isomer in ring_position_isomers(smiles, reaction.get("reactants", [])):
            add(isomer, f"Position isomer of product {index}", "Possible regioisomer",
                "The group this reaction adds, at another position of the same aromatic ring. Position isomers often "
                "form together and have similar spectra. It starts unticked.", suggested=False)
    if not wittig:
        warnings.append("No supported Wittig reagent was recognized. This local checklist applies fixed rules "
                        "to the supplied structures.")
    for found in reagent_byproducts(reacting_reagents(reaction)):
        add(found["smiles"], found["name"], "Reagent by-product", found["reason"])
    for key in ("reagents", "reactants", "products"):
        for found in (form for smiles in reaction.get(key) or [] for form in forms(smiles, reaction)):
            add(found["smiles"], found["name"], "Reagent by-product" if key == "reagents" else "Other form of a drawn compound",
                found["reason"], form_of=found["form_of"])
    named = named_conditions(reaction)
    for found in reagent_actions(reaction, named):
        add(found["smiles"], found["name"], found["role"], found["reason"], suggested=found["ticked"])
    repeats = repeated_steps(reaction)
    own = sum(found["own"] for found in repeats)
    for found in repeats:
        if found.get("released"):
            entry = _co_product(found["smiles"], found["name"], "the step that gives the drawn product")
            add(found["smiles"], entry["name"], entry["role"], entry["reason"])
        elif found["own"]:
            add(found["smiles"], found["name"] + " again", "Possible repeat of the reaction",
                "The step that gives the drawn product, at another site, on the product itself, or between two "
                "copies of one species." + ("" if own <= MOST_REPEATS_TICKED else
                f" This scheme gives {own} such structures, so they start unticked."), suggested=own <= MOST_REPEATS_TICKED)
    # Every side reaction whose functional group is present is listed. It starts ticked when the
    # scheme names something that promotes it, or describes no conditions or workup to judge by.
    described = any(str(reaction.get(key) or "").strip() for key in ("conditions", "workup"))
    for found in template_side_products(list(reaction.get("reactants", [])) + list(reaction.get("products", []))):
        words = [word for condition in found["promoted_by"] or () for word in named[condition]]
        suggested = found["promoted_by"] is None or not described or bool(words)
        if found.get("released") and not words:   # what leaves is listed with a step the scheme promotes, not one ticked for want of conditions
            continue
        add(found["smiles"], found["name"], found.get("role", "Possible side product"), found["reason"] + (
            " The scheme names " + ", ".join(words) + "." if words else "" if suggested else
            " Nothing in the supplied conditions promotes it, so it starts unticked."), suggested=suggested)
    wider = []
    for found in template_side_products(list(reaction.get("reactants", [])) + list(reaction.get("products", [])), WIDER_REACTIONS):
        words = [word for condition in found["promoted_by"] for word in named[condition]]
        if words:
            add(found["smiles"], found["name"], found.get("role", "Possible side product"), found["reason"] + " The scheme names " + ", ".join(words) + ".")
        elif not found.get("released"):
            wider.append(dict(found, reason=found["reason"] + " A less specific possibility; it starts unticked."))
    hal_atoms = [z for cond, z in (("chloride", 17), ("bromide", 35), ("iodide", 53)) if named.get(cond)]
    for smiles in list(reaction.get("reactants", [])) + list(reaction.get("products", [])):
        mol = Chem.MolFromSmiles(smiles)
        for item in ring_openings(mol, nucleophiles=(), water=True, halides=hal_atoms):
            wider.append({"smiles": item["smiles"], "name": item["name"], "reason": item["reason"] + " It starts unticked."})
        for item in intramolecular_cyclizations(mol):
            wider.append({"smiles": item["smiles"], "name": item["name"], "reason": item["reason"] + " It starts unticked."})
    wider += [{"smiles": found["smiles"], "name": found["name"] + " product", "reason":
               "Two species in the flask could also react this way, although it is not the step that gives the drawn "
               "product. It starts unticked."} for found in repeats if not found["own"]]
    if len(wider) > MOST_WIDER:
        warnings.append(f"{len(wider)} less likely side products fit this scheme; the first {MOST_WIDER} are listed.")
    for found in wider[:MOST_WIDER]:
        add(found["smiles"], found["name"], "Less likely side product", found["reason"], suggested=False)
    workup = str(reaction.get("workup", "")).lower()
    if "ethyl acetate" in workup:
        add("CCOC(C)=O", "Ethyl acetate", "Possible workup residue",
            "The supplied workup uses ethyl acetate; residual solvent is possible after evaporation.")
    # One name, one structure: the two products of one ester hydrolysis, or the same step on two esters, would
    # otherwise share "Ester hydrolysis product" on every card, label and report line.
    shared = Counter(item["name"] for item in items.values())
    for item in items.values():
        formula = rdMolDescriptors.CalcMolFormula(Chem.MolFromSmiles(item["smiles"]))
        if shared[item["name"]] > 1 and formula not in item["name"]:
            item["name"] += f" ({formula})"
    shared, met = Counter(item["name"] for item in items.values()), Counter()
    for item in items.values():   # isomers share a formula as well
        if shared[item["name"]] > 1:
            met[item["name"]] += 1
            item["name"] += f", isomer {met[item['name']]}"
    for item in items.values():
        if peaks:
            from .lcms import mass_grade
            grade, found = mass_grade(item["smiles"], peaks, mz_tolerance_da, polarity)
            if grade:
                item["suggested"] = item["mass_seen"] = True
                item["reason"] += " Its mass is seen in the LC-MS run: " + ", ".join(f"m/z {mz:g} {adduct}" for mz, adduct in found) + "."
            continue
        matches = mass_matches(item["smiles"], observed_mz, tolerance_da=mz_tolerance_da, polarity=polarity, neutral=True)   # typed masses
        if matches:
            item["suggested"] = item["mass_seen"] = True
            item["reason"] += " Observed " + ", ".join(f"m/z {m['mz']:g} fits {m['adduct']}" for m in matches) + "."
    return {"method": CHECKLIST_VERSION, "reaction_family": "Wittig" if wittig else "Unrecognized",
            "candidates": list(items.values()), "warnings": warnings,
            "limitation": "A local chemical checklist, not an ML prediction or an exhaustive side-product "
                          "search: on 229 published process reactions it listed about a third of the impurities "
                          "that formed. Structures are possibilities; none is evidence of presence."}


# Internal standards offered where a new analysis is set up. Only the structure is used: the chosen one is listed
# and predicted like a drawn species, so no shift is stored here.
INTERNAL_STANDARDS = [
    ("1,3,5-Trimethoxybenzene", "COc1cc(OC)cc(OC)c1"), ("Mesitylene", "Cc1cc(C)cc(C)c1"),
    ("Dibromomethane", "BrCBr"), ("1,1,2,2-Tetrachloroethane", "ClC(Cl)C(Cl)Cl"), ("Dimethyl sulfone", "CS(C)(=O)=O"),
    ("1,4-Dimethoxybenzene", "COc1ccc(OC)cc1"), ("1,4-Dinitrobenzene", "O=[N+]([O-])c1ccc(cc1)[N+](=O)[O-]"),
    ("Durene", "Cc1cc(C)c(C)cc1C"), ("Hexamethylbenzene", "Cc1c(C)c(C)c(C)c(C)c1C"),
    ("Hexamethyldisiloxane", "C[Si](C)(C)O[Si](C)(C)C"), ("1,4-Bis(trimethylsilyl)benzene", "C[Si](C)(C)c1ccc(cc1)[Si](C)(C)C"),
    ("4,4'-Di-tert-butylbiphenyl", "CC(C)(C)c1ccc(cc1)-c1ccc(cc1)C(C)(C)C"),
    ("3,5-Dibromobenzotrifluoride", "FC(F)(F)c1cc(Br)cc(Br)c1"),
]


def choose_standard(controller, name, smiles: str = "") -> None:
    """Record the internal standard of this analysis by its name in `INTERNAL_STANDARDS`, or any compound by its name
    and ``smiles``; an empty name removes the choice."""
    from .providers import load_settings

    known = dict(INTERNAL_STANDARDS)
    if name and not smiles and name not in known:
        raise ValueError(f"{name} is not on the list of internal standards.")
    with controller.lock, controller.store.transaction():
        settings = {key: value for key, value in load_settings(controller.store).items() if key != "internal_standard"}
        if name:
            settings["internal_standard"] = {"name": name, "smiles": smiles or known[name]}
        controller.store.put("settings", settings)
        controller.change("Internal standard chosen")


def register_standard(controller):
    """List the internal standard chosen for this analysis as a drawn species is listed; returns its compound id, or None."""
    from .providers import load_settings

    chosen = load_settings(controller.store).get("internal_standard")
    return controller.add_structure(chosen["smiles"], chosen["name"], source="Internal standard")["id"] if chosen else None


def register_checklist(controller, reaction: dict, selected=None) -> dict:
    """Register chosen hypotheses atomically, retaining the exact source scheme."""
    checklist = reaction_checklist(reaction)
    wanted = set(selected) if selected is not None else {c["smiles"] for c in checklist["candidates"] if c["suggested"]}
    key = input_hash({"method": CHECKLIST_VERSION, "reaction": reaction,
                      "selected": sorted(selected) if selected is not None else None})
    with controller.lock, controller.store.transaction():
        existing = controller.store.list("generation", checklist_key=key, status="completed")
        if existing:
            return existing[0]
        prior_ids = {c["id"] for c in controller.store.list("candidate")}
        run = controller.store.put("generation", {"method": CHECKLIST_VERSION, "checklist_key": key,
            "reaction_id": reaction.get("id"), "reaction_snapshot": reaction,
            "roles_reviewed": bool(reaction.get("roles_reviewed", reaction.get("reviewed", False))),
            "status": "registering", "created_at": timestamp(), **checklist})
        ids = []
        for item in checklist["candidates"]:
            if item["smiles"] not in wanted:
                continue
            candidate = controller.add_structure(item["smiles"], item["name"],
                                                 source="Reaction checklist · " + item["role"])
            provenance = list(candidate.get("generation_provenance", []))
            if candidate.get("name") in {entry.get("name") for entry in provenance}:
                candidate["name"] = item["name"]   # a name an earlier checklist gave, not the chemist's: it follows the checklist
            provenance.append({"generation_run_id": run["id"], "method": CHECKLIST_VERSION, **item})
            candidate["generation_provenance"] = provenance
            candidate.update({key: item[key] for key in ("form_of", "preformed_ion") if key in item})   # read by amounts and by mass matching
            controller.store.put("candidate", candidate)
            ids.append(candidate["id"])
        run.update(status="completed", registered_candidate_ids=ids,
                   added_candidate_ids=[i for i in ids if i not in prior_ids])
        controller.store.put("generation", run)
        controller.change("Reaction checklist registered; hypotheses require spectral assessment", candidates=True)
        return run
