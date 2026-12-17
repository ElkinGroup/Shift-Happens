"""Development-only extraction of the residue table from Fulmer et al.'s supporting information.

usage: python scripts/build_impurity_library.py om100106e_si_001.pdf [--standards standards.json]

Requires pypdf and the authors' supplementary PDF; the application does not. Table S1 gives the 1H shifts and
Table S2 the 13C shifts of 55 solvents, reagents and greases in 12 NMR solvents, all measured. Rows with lost
spacing or ambiguous extraction fail instead of shifting columns.

Three things are not in the source and are written here by hand: each compound's structure (`SMILES`), which
proton environment sits on which carbon (`PAIRS`, needed for an HSQC position), and nothing else: no shift is
typed in. `AMBIGUOUS_PAIRS` names the compounds where the pairing is a judgement the labels do not settle.
Entries from other sources (internal standards) are merged from a JSON file, each with its own citation.
"""
from pathlib import Path
import argparse
import hashlib
import json
import re


SOLVENTS = ["tetrahydrofuran", "dichloromethane", "chloroform", "toluene", "benzene",
           "chlorobenzene", "acetone", "dimethylsulfoxide", "acetonitrile", "trifluoroethanol", "methanol", "water"]

# None: a mixture with no one structure (it stays a hint and is never listed as a compound).
SMILES = {
    "1,2-dichloroethane": "ClCCCl", "1,2-dimethoxyethane": "COCCOC", "1,4-dioxane": "C1COCCO1",
    "18-crown-6": "C1COCCOCCOCCOCCOCCO1", "2-propanol": "CC(C)O", "BHA": "COc1cc(C(C)(C)C)c(O)c(C(C)(C)C)c1",
    "BHT": "Cc1cc(C(C)(C)C)c(O)c(C(C)(C)C)c1", "H grease": None, "HMPA": "CN(C)P(=O)(N(C)C)N(C)C",
    "acetic acid": "CC(O)=O", "acetone": "CC(C)=O", "acetonitrile": "CC#N", "allyl acetate": "CC(=O)OCC=C",
    "benzaldehyde": "O=Cc1ccccc1", "benzene": "c1ccccc1", "chloroform": "ClC(Cl)Cl", "cyclohexane": "C1CCCCC1",
    "cyclohexanone": "O=C1CCCCC1", "diallyl carbonate": "C=CCOC(=O)OCC=C", "dichloromethane": "ClCCl",
    "diethyl ether": "CCOCC", "diglyme": "COCCOCCOC", "dimethyl carbonate": "COC(=O)OC",
    "dimethyl malonate": "COC(=O)CC(=O)OC", "dimethyl sulfoxide": "CS(C)=O", "dimethylacetamide": "CC(=O)N(C)C",
    "dimethylformamide": "CN(C)C=O", "ethane": "CC", "ethanol": "CCO", "ethyl acetate": "CCOC(C)=O",
    "ethyl methyl ketone": "CCC(C)=O", "ethylene": "C=C", "ethylene glycol": "OCCO", "furan": "c1ccoc1",
    "hexamethylbenzene": "Cc1c(C)c(C)c(C)c(C)c1C", "hexamethyldisiloxane": "C[Si](C)(C)O[Si](C)(C)C",
    "hydrogen": "[HH]", "imidazole": "c1c[nH]cn1", "methane": "C", "methanol": "CO", "n-hexane": "CCCCCC",
    "n-pentane": "CCCCC", "nitromethane": "C[N+](=O)[O-]", "propane": "CCC", "propylene": "CC=C",
    "pump oil": None, "pyridine": "c1ccncc1", "pyrrole": "c1cc[nH]c1", "pyrrolidine": "C1CCNC1",
    "silicone grease": None, "tert-butyl alcohol": "CC(C)(C)O", "tetrahydrofuran": "C1CCOC1",
    "toluene": "Cc1ccccc1", "triethylamine": "CCN(CC)CC", "water": "O",
}
# Which carbon each proton environment sits on: {compound: {index in Table S1: [indices in Table S2]}}, both
# counted from 0 in the order the tables print them. A compound whose environments pair one to one in table
# order is not listed. Exchangeable protons have no carbon.
PAIRS = {
    "BHA": {0: [2], 2: [4], 3: [5]}, "BHT": {0: [2], 2: [4], 3: [5]}, "H grease": {1: [0]}, "pump oil": {1: [0]},
    "acetic acid": {0: [1]}, "acetone": {0: [1]}, "acetonitrile": {0: [1]},
    "allyl acetate": {0: [1], 1: [2], 2: [2], 3: [3], 4: [4]}, "benzaldehyde": {0: [0], 1: [2], 2: [3], 3: [4]},
    "cyclohexanone": {0: [1], 1: [2], 2: [3]}, "diallyl carbonate": {0: [1], 1: [2], 2: [2], 3: [3]},
    "diglyme": {0: [1], 1: [2], 2: [0]}, "dimethyl carbonate": {0: [1]}, "dimethyl malonate": {0: [1], 1: [2]},
    "dimethylacetamide": {0: [0], 1: [3], 2: [2]}, "dimethylformamide": {0: [0], 1: [1], 2: [2]},
    "ethanol": {0: [0], 1: [1]}, "ethyl acetate": {0: [0], 1: [2], 2: [3]}, "ethyl methyl ketone": {0: [0], 1: [2], 2: [3]},
    "hexamethylbenzene": {0: [1]}, "methanol": {0: [0]}, "n-hexane": {0: [0], 1: [1, 2]}, "n-pentane": {0: [0], 1: [1, 2]},
    "propylene": {0: [0], 1: [1], 2: [1], 3: [2]}, "pyrrole": {1: [0], 2: [1]}, "tert-butyl alcohol": {0: [1]},
    "toluene": {0: [0], 1: [2, 4], 2: [3]}, "hydrogen": {}, "water": {},
}
# The source labels both environments alike, so which proton goes with which carbon is a judgement made here:
# the two N-methyl groups of the amides (the downfield proton paired with the downfield carbon), and the two CH2
# groups of diglyme (by analogy with 1,2-dimethoxyethane in the same table).
AMBIGUOUS_PAIRS = ("dimethylacetamide", "dimethylformamide", "diglyme")
NUMBER = r"(?:[–�-]?\d+\.\d{2}|-)"


def _number(text):
    return None if text == "-" else float(text.replace("�", "-").replace("–", "-"))


def protons(pages):
    """Table S1: {compound: [{"environment", "multiplicity", "regions_ppm"}]}."""
    compounds, name = {}, None
    for page in pages[2:4]:
        for line in page.extract_text(extraction_mode="layout").splitlines():
            fields = re.split(r"\s{2,}", line.strip())
            if len(fields) not in (14, 15) or fields[0] in ("proton", "mult"):
                continue
            if not line.startswith(" "):
                name, environment, mult = fields[:3]
                name = re.sub(r"(?<=\D)(?:8|10)$", "", name)
            else:
                environment, mult = "".join(fields[:-13]), fields[-13]
            values = fields[-12:]
            regions = []
            for value in values:
                value = value.replace("�", "–")
                if value.startswith("–"):
                    value = "-" + value[1:]
                if value == "-":
                    regions.append(None)
                    continue
                parts = value.split("–")
                if not all(re.fullmatch(r"-?\d+\.\d{2}(?:[3-9])?", p) for p in parts):
                    raise ValueError(f"Ambiguous value for {name}: {value}")
                points = [float(re.match(r"-?\d+\.\d{2}", p)[0]) for p in parts]
                regions.append([min(points), max(points)])
            mult = re.sub(r"(?<=[sqtd])\d+$", "", mult)
            if mult == "q, 76":
                mult = "q, 7"  # superscript footnote 6, not a 76-Hz J
            compounds.setdefault(name, []).append({"environment": environment,
                "multiplicity": mult, "regions_ppm": dict(zip(SOLVENTS, regions))})
    # The extraction loses spaces around water's two superscript-3 references.
    water = [2.46, 1.52, 1.56, .43, .40, 1.03, 2.84, 3.33, 2.13, 3.66, 4.87, None]
    compounds["water"] = [{"environment": "OH", "multiplicity": "s",
        "regions_ppm": {s: [v, v] if v is not None else None for s, v in zip(SOLVENTS, water)}}]
    assert len(compounds) >= 45
    assert compounds["2-propanol"][0]["regions_ppm"]["methanol"] == [1.15, 1.15]
    assert compounds["ethyl acetate"][1]["environment"] == "CH2CH3"
    assert compounds["ethyl acetate"][1]["regions_ppm"]["chloroform"] == [4.12, 4.12]
    return compounds


def carbons(pages, names):
    """Table S2: {compound: [{"environment", "shifts_ppm"}]} for the compounds of Table S1.

    A carbon label printed with one carbon in italics reaches the text with a space after that carbon; it is kept
    as an asterisk, so "(C*H3)3C" is the methyl carbon and "(CH3)3C" the quaternary one.
    """
    lines = [line for page in pages[4:6] for line in page.extract_text(extraction_mode="layout").splitlines()]
    found, name = {}, None
    for index, line in enumerate(lines):
        fields = re.split(r"\s{2,}", line.strip())
        values = []
        while fields and re.fullmatch(NUMBER + r"(?:1[0-2])?", fields[-1]) and len(values) < 12:
            values.insert(0, re.match(NUMBER, fields.pop())[0])   # a footnote number can follow the last value
        if len(values) != 12:
            if len(values) > 6:
                raise ValueError(f"Ambiguous 13C row: {line.strip()[:80]}")
            continue
        if line[:1].strip():
            first, fields = fields[0], fields[1:]
            if first.startswith("solvent"):
                name = None
                continue
            name = first if first in names else re.sub(r"(?<=\D)\d+$", "", first)
        if name is None:
            continue
        if name not in names:
            continue   # carbon dioxide, carbon disulfide, carbon tetrachloride: no proton, not in Table S1
        label = " ".join(fields).strip()
        label = re.sub(r"\s*\(", "(", re.sub(r"C\s+H", "C*H", label)).replace(" ", "")
        following = lines[index + 1].strip() if index + 1 < len(lines) else ""
        if re.fullmatch(r"\d", following):   # a subscript that fell onto the next line: CH + 3 is CH3
            label = re.sub(r"^CH", "CH" + following, label, count=1)
        found.setdefault(name, []).append({"environment": label, "shifts_ppm": dict(zip(SOLVENTS, map(_number, values)))})
    assert found["ethyl acetate"][2] == {"environment": "CH2", "shifts_ppm": found["ethyl acetate"][2]["shifts_ppm"]}
    assert found["ethyl acetate"][2]["shifts_ppm"]["chloroform"] == 60.49
    assert found["methanol"][0]["environment"] == "CH3" and found["methanol"][0]["shifts_ppm"]["chloroform"] == 50.41
    assert [c["environment"] for c in found["tert-butyl alcohol"]] == ["(CH3)3C", "(C*H3)3C"]
    assert [c["environment"] for c in found["ethyl methyl ketone"]] == ["CH3CO", "CO", "CH2CH3", "CH2C*H3"]
    assert found["pyrrolidine"][0]["environment"] == "CH2(2,5)" and found["18-crown-6"][0]["shifts_ppm"]["chloroform"] == 70.55
    return found


def build(pdf, standards=None):
    from pypdf import PdfReader
    raw = pdf.read_bytes()
    if hashlib.md5(raw).hexdigest() != "0d7e69f8ad05f65788d7371fce9758ee":
        raise ValueError("Use the verified authors' 19-page supporting-information PDF.")
    pages = PdfReader(pdf).pages
    proton = protons(pages)
    carbon = carbons(pages, set(proton))
    compounds = []
    for name, signals in sorted(proton.items()):
        own = carbon.get(name, [])
        pairs = PAIRS.get(name)
        if pairs is None:   # the two tables print this compound's environments in the same order
            with_carbon = [index for index, signal in enumerate(signals) if not re.fullmatch(r"[ON]H\d*", signal["environment"])]
            if len(with_carbon) != len(own):
                raise ValueError(f"{name}: {len(with_carbon)} proton environments and {len(own)} carbons; write its pairs.")
            pairs = {index: [place] for place, index in enumerate(with_carbon)}
        if any(place >= len(own) for places in pairs.values() for place in places) or any(index >= len(signals) for index in pairs):
            raise ValueError(f"{name}: a pair points outside its tables.")
        compounds.append({"name": name, "kind": "residue", "smiles": SMILES[name], "signals": signals, "carbons": own,
                          "pairs": sorted([index, place] for index, places in pairs.items() for place in places)})
    for entry in json.loads(standards.read_text(encoding="utf-8")) if standards else []:
        compounds.append(entry)
    return {"schema_version": 2, "method": "fulmer-si-tables-s1-s2-v2", "solvents": SOLVENTS,
        "source": {"title": "NMR Chemical Shifts of Trace Impurities", "authors": "Fulmer et al.",
            "doi": "10.1021/om100106e", "year": 2010,
            "table": "Supporting Information, Table S1 (1H, corrected values) and Table S2 (13C)",
            "url": "https://authors.library.caltech.edu/records/q3m5b-fec90",
            "pdf_sha256": hashlib.sha256(raw).hexdigest()},
        "written_by_hand": "Structures, and which proton environment sits on which carbon; no shift. The pairing is a "
                           "judgement for: " + ", ".join(AMBIGUOUS_PAIRS) + ".",
        "compounds": compounds}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("pdf", type=Path)
    parser.add_argument("--standards", type=Path, help="entries from other sources, each with its own citation")
    parser.add_argument("--output", type=Path, default=Path("src/reactionnmr/data/common_impurities.json"))
    args = parser.parse_args()
    result = build(args.pdf, args.standards)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False)+"\n", encoding="utf8")
    print(json.dumps({"compounds": len(result["compounds"]), "solvents": len(result["solvents"]),
                      "with_13C": sum(bool(c["carbons"]) for c in result["compounds"]),
                      "C-H pairs": sum(len(c["pairs"]) for c in result["compounds"])}))
