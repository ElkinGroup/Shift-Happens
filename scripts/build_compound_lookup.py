"""Make ``src/reactionnmr/data/compound_lookup.zip``: predicted HSQC cross-peaks of the molecules of patent reactions.

Three steps, each a subcommand.

    python scripts/build_compound_lookup.py census <molecules.tsv> <every-nth-reaction> <file.rsmi> [<file.rsmi> ...]
    python scripts/build_compound_lookup.py predict <structures.tsv> <out.jsonl> <first> <count> <threads>
    python scripts/build_compound_lookup.py pack <structures.tsv> <out.zip> <predicted.jsonl> [<predicted.jsonl> ...]

census   counts the molecules of Lowe's US-patent reactions (CC0, figshare 10.6084/m9.figshare.5104873, the
         ``*_smiles.rsmi`` files) by the number of sampled reactions each appears in, most frequent first.
predict  CSP5 shift centres for one stretch of a structure list (SMILES in the first column), as the app's batched
         route asks for them (workers/csp5.py ``predict_many``): generic CSP5q-1H and CSP5q-13C, one conformer made
         by CSP5, seed 2026, CPU. Needs the ``predict`` extra and the csp5 package. A few structures never finish
         CSP5's conformer step: run stretches of a few hundred, each as its own process under a time limit.
pack     writes the index: SMILES in list order, the number of reactions each was counted in, and its cross-peaks.

The structure list packed on 2026-11-20 was the 100,000 most frequent census molecules and every 32nd of the rest.
"""
from __future__ import annotations

import hashlib
import json
import re
import sys
import zipfile
from collections import Counter
from pathlib import Path

ALLOWED = {1, 5, 6, 7, 8, 9, 14, 15, 16, 17, 35, 53}             # census: H B C N O F Si P S Cl Br I
PREDICTED = {1, 6, 7, 8, 9, 14, 15, 16, 17, 35, 53}             # what CSP5 has element tokens for
MAP = re.compile(r":\d+\]")
H_OFFSET, H_STEP, C_OFFSET, C_STEP = 5., .001, 50., .01        # shifts are stored as unsigned 16-bit steps above an offset


def census(out, step, *files):
    """One line per molecule: canonical SMILES, reactions, heavy atoms. Neutral, one fragment, 3-40 heavy atoms, a C-H."""
    from rdkit import Chem, RDLogger
    RDLogger.DisableLog("rdApp.*")
    raw, reactions = Counter(), 0
    for name in files:
        with open(name, encoding="utf-8") as handle:
            next(handle)
            for number, line in enumerate(handle):
                if number % int(step):
                    continue
                reactions += 1
                text = line.split("\t", 1)[0].split(" ", 1)[0]
                raw.update(set(MAP.sub("]", text).replace(">", ".").split(".")))
    counts, atoms = Counter(), {}
    for text, count in raw.items():
        mol = Chem.MolFromSmiles(text)
        if mol is None or not 3 <= mol.GetNumAtoms() <= 40 or Chem.GetFormalCharge(mol):
            continue
        if any(a.GetAtomicNum() not in ALLOWED or a.GetIsotope() or a.GetNumRadicalElectrons()
               or (a.GetFormalCharge() and a.GetAtomicNum() not in (7, 8)) for a in mol.GetAtoms()):
            continue
        if not any(a.GetAtomicNum() == 6 and a.GetTotalNumHs() for a in mol.GetAtoms()):
            continue
        key = Chem.MolToSmiles(mol)
        counts[key] += count
        atoms[key] = mol.GetNumAtoms()
    with open(out, "w", encoding="utf-8") as handle:
        for key, count in counts.most_common():
            handle.write(f"{key}\t{count}\t{atoms[key]}\n")
    print(reactions, "reactions sampled,", len(counts), "molecules kept")


def cross_peaks(mol, shifts):
    """A molecule with hydrogens and its shifts by atom index -> HSQC cross-peaks, as ``multispectral.hc_signals`` makes them.

    One per protonated carbon; carbons the structure makes equivalent share one at their mean; hydrogens of one
    carbon more than 0.1 ppm apart give two; carbons on boron are left out.
    """
    from rdkit import Chem
    rank = list(Chem.CanonicalRankAtoms(mol, breakTies=False))
    classes = {}
    for atom in mol.GetAtoms():
        if atom.GetAtomicNum() != 6 or atom.GetIdx() not in shifts or any(n.GetAtomicNum() == 5 for n in atom.GetNeighbors()):
            continue
        for neighbour in atom.GetNeighbors():
            if neighbour.GetAtomicNum() == 1 and neighbour.GetIdx() in shifts:
                classes.setdefault(rank[atom.GetIdx()], []).append((shifts[neighbour.GetIdx()], shifts[atom.GetIdx()]))
    found = []
    for pairs in classes.values():
        carbon = sum(c for _, c in pairs) / len(pairs)
        protons = sorted(h for h, _ in pairs)
        clusters = [[protons[0]]]
        for h in protons[1:]:
            if h - clusters[-1][-1] <= .1:
                clusters[-1].append(h)
            else:
                clusters.append([h])
        found.extend([round(sum(cluster) / len(cluster), 3), round(carbon, 2)] for cluster in clusters)
    return sorted(found)


def refusal(mol):
    """Why CSP5, as the app calls it, does not take a structure; None when it does."""
    from rdkit import Chem
    if mol is None:
        return "unreadable"
    if any(a.GetAtomicNum() not in PREDICTED for a in mol.GetAtoms()):
        return "unsupported element"
    if len(Chem.GetMolFrags(mol)) != 1:
        return "more than one fragment"
    if any(s.specified != Chem.StereoSpecified.Specified for s in Chem.FindPotentialStereo(mol)):
        return "undefined stereo"
    if Chem.AddHs(mol).GetNumAtoms() > 160:
        return "too large"
    return None


def predict(source, out, first, count, threads):
    """One JSON line per structure: ``{"s", "hc": [[1H, 13C], ...]}`` or ``{"s", "failed": reason}``."""
    import torch
    from csp5.api import predict_smiles
    from rdkit import Chem, RDLogger
    RDLogger.DisableLog("rdApp.*")
    torch.set_num_threads(int(threads))
    with open(source, encoding="utf-8") as handle:
        wanted = [line.split("\t", 1)[0].strip() for line in handle][int(first):int(first) + int(count)]
    with open(out, "w", encoding="utf-8") as handle:
        for start in range(0, len(wanted), 200):
            batch, usable, rows = wanted[start:start + 200], [], {}
            for text in batch:
                why = refusal(Chem.MolFromSmiles(text))
                if why:
                    rows[text] = {"s": text, "failed": why}
                else:
                    usable.append(text)
            found = {}
            for nucleus, model in (("1H", "CSP5q-1H"), ("13C", "CSP5q-13C")) if usable else ():
                answer = predict_smiles(usable, nucleus=nucleus, model_name=model, device="cpu", batch_size=16, random_seed=2026)
                table = {}
                for row in answer.predictions.to_dict(orient="records"):
                    table.setdefault(int(row["molecule_id"]), {})[int(row["atom_index"])] = float(row["shift_ppm"])
                for record in answer.molecule_records:
                    entry = found.setdefault(usable[int(record.molecule_id)], {"mol": record.mol, "shifts": {}, "seen": 0})
                    if entry["mol"].GetNumAtoms() == record.mol.GetNumAtoms():
                        entry["shifts"].update(table.get(int(record.molecule_id), {}))
                        entry["seen"] += 1
            for text in usable:
                entry = found.get(text)
                if entry is None or entry["seen"] != 2:
                    rows[text] = {"s": text, "failed": "no prediction"}
                elif Chem.MolToSmiles(Chem.RemoveHs(entry["mol"])) != Chem.MolToSmiles(Chem.MolFromSmiles(text)):
                    rows[text] = {"s": text, "failed": "other structure returned"}   # never keep shifts of another structure
                else:
                    rows[text] = {"s": text, "hc": cross_peaks(entry["mol"], entry["shifts"])}
            for text in batch:
                handle.write(json.dumps(rows[text]) + "\n")
            handle.flush()


def pack(structures, out, *predicted):
    """The index as one zip of flat arrays; its provenance, counts and a hash of the arrays are inside it."""
    import numpy as np
    order = {}
    with open(structures, encoding="utf-8") as handle:
        for line in handle:
            fields = line.split()
            order.setdefault(fields[0], int(fields[1]))
    peaks, failed = {}, Counter()
    for name in predicted:
        with open(name, encoding="utf-8") as handle:
            for line in handle:
                row = json.loads(line)
                if row.get("hc"):
                    peaks.setdefault(row["s"], row["hc"])
                elif "failed" in row:
                    failed[row["failed"]] += 1
                else:
                    failed["no C-H signal"] += 1
    kept = [text for text in order if text in peaks]
    flat = np.array([pair for text in kept for pair in peaks[text]], dtype=float).reshape(-1, 2)
    arrays = {
        "smiles.txt": "\n".join(kept).encode("utf-8"),
        "reactions.u4": np.array([order[text] for text in kept], dtype="<u4").tobytes(),
        "signals.u1": np.array([len(peaks[text]) for text in kept], dtype="u1").tobytes(),
        "carbons.u1": np.array([len({c for _, c in peaks[text]}) for text in kept], dtype="u1").tobytes(),
        "proton.u2": np.round((flat[:, 0] + H_OFFSET) / H_STEP).clip(0, 65535).astype("<u2").tobytes(),
        "carbon.u2": np.round((flat[:, 1] + C_OFFSET) / C_STEP).clip(0, 65535).astype("<u2").tobytes()}
    digest = hashlib.sha256(b"".join(arrays[name] for name in sorted(arrays))).hexdigest()
    provenance = {
        "schema_version": 1, "compounds": len(kept), "signals": int(len(flat)), "arrays_sha256": digest,
        "encoding": {"proton.u2": f"(ppm + {H_OFFSET:g}) / {H_STEP:g}", "carbon.u2": f"(ppm + {C_OFFSET:g}) / {C_STEP:g}",
                     "order": "most frequent in the sampled reactions first; signals of one compound are contiguous"},
        "structures": {"source": "Lowe, Chemical reactions from US patents (1976-Sep2016), figshare 10.6084/m9.figshare.5104873, CC0",
                       "listed": len(order), "not_predicted": dict(failed),
                       "kept": "neutral, one fragment, 3-40 heavy atoms, at least one C-H, H B C N O F Si P S Cl Br I"},
        "prediction": {"model": "CSP5q-1H / CSP5q-13C (generic; the solvent is not an input)", "csp5": "0.2.19", "torch": "2.15.0+cpu",
                       "conformers": 1, "seed": 2026, "rule": "multispectral.hc_signals"},
        "script": "scripts/build_compound_lookup.py"}
    arrays["provenance.json"] = json.dumps(provenance, indent=1).encode("utf-8")
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as archive:
        for name in sorted(arrays):
            archive.writestr(zipfile.ZipInfo(name, date_time=(1980, 1, 1, 0, 0, 0)), arrays[name], zipfile.ZIP_DEFLATED, 9)   # the same bytes on every run
    print(len(kept), "compounds,", len(flat), "signals;", Path(out).stat().st_size, "bytes; file sha256", hashlib.sha256(Path(out).read_bytes()).hexdigest())


if __name__ == "__main__":
    {"census": census, "predict": predict, "pack": pack}[sys.argv[1]](*sys.argv[2:])
