"""Pinned offline CSP5q inference; source-order atom mapping and checked geometry.

The app supplies a MOL block and the pinned runtime manifest. CSP5 and PyTorch are imported only in
the worker process, never in the window. No model files are fetched here.
"""
from __future__ import annotations

from hashlib import sha256
from importlib import metadata
import math
from pathlib import Path
import sys
import time

from . import MIRROR_ONLY, WorkerError, one_enantiomer, open_stereo, submitted_smiles

SUPPORTED_ATOMIC_NUMBERS = frozenset({1, 6, 7, 8, 9, 14, 15, 16, 17, 35, 53})
VERSION = "0.2.19"
MODELS = {"1H": "CSP5q-1H", "13C": "CSP5q-13C"}
LIMITATIONS = [
    "Chemical-shift centers only: no J couplings, multiplicities or quantitative line shapes.",
    "Per-atom quantiles are calibrated on held-out NMRexp-like chemistry; rare chemistry and out-of-distribution coverage are not established.",
    "Generic CSP5q models are used; the selected sample solvent is recorded but is not an input to these models.",
    "Shift uncertainty is not a probability that a candidate is present and does not estimate concentration or yield.",
]
ION_LIMITATION = ("Charged species, predicted as the isolated ion: the counter-ion, ion pairing and exchange are not modelled, and "
                  "ions are sparse in the training data, so the intervals may be too narrow, most of all at carbons without "
                  "hydrogens on or beside the charged atom.")


_CHECKED = set()     # (file, digest) pairs this process has already verified


def identity(mol):
    from rdkit import Chem
    graph = Chem.Mol(mol)
    for atom in graph.GetAtoms():
        atom.SetAtomMapNum(0)
    smiles = Chem.MolToSmiles(Chem.RemoveHs(graph), canonical=True, isomericSmiles=True)
    return smiles, sha256(("rdkit-isomeric-v1:" + smiles).encode()).hexdigest()


def unusable(mol):
    """Why CSP5 cannot take this structure, as (sentence, code); None when it can."""
    from rdkit import Chem
    missing = sorted({a.GetSymbol() for a in mol.GetAtoms() if a.GetAtomicNum() not in SUPPORTED_ATOMIC_NUMBERS})
    if missing:
        return "CSP5 has no trained element token for: " + ", ".join(missing), "unsupported_elements"
    if len(Chem.GetMolFrags(mol)) != 1:
        return "CSP5 predicts one connected species at a time; draw an ion without its counter-ion.", "unsupported_structure"
    if any(a.HasQuery() or a.GetNumRadicalElectrons() or a.GetIsotope() for a in mol.GetAtoms()):
        return "Resolve queries, radicals and isotope labels before prediction.", "unsupported_structure"
    if mol.GetStereoGroups() or (open_stereo(mol) and one_enantiomer(mol) is None):
        return "Specify stereochemistry before geometry prediction.", "undefined_stereo"
    return None


def prepare_structure(request):
    """Appending H preserves every saved atom, including existing explicit H."""
    from rdkit import Chem
    text = request.get("mol_block")
    if not isinstance(text, str) or not text.strip() or len(text) > 1_000_000:
        raise WorkerError("A complete molecular MOL block is required.", "invalid_structure")
    mol = Chem.MolFromMolBlock(text, removeHs=False, strictParsing=True)
    if mol is None or not mol.GetNumAtoms() or mol.GetNumAtoms() > 160:
        raise WorkerError("Restore a molecule with at most 160 atoms.", "invalid_structure")
    refusal = unusable(mol)
    if refusal:
        raise WorkerError(*refusal)
    smiles, key = identity(mol)
    if request.get("identity_key") != key:
        raise WorkerError("Saved molecular identity differs from the supplied MOL block.", "identity_mismatch")
    source_count = mol.GetNumAtoms()
    ids = request.get("atom_ids")
    if (not isinstance(ids, list) or len(ids) != source_count
            or any(not isinstance(v, str) or not v or len(v) > 300 for v in ids) or len(set(ids)) != source_count):
        raise WorkerError("Saved atom IDs do not match the MOL atom order.", "invalid_atom_map")
    if open_stereo(mol):   # a choice between mirror images only (unusable() refused any other): one of them, same atom order
        mol = one_enantiomer(mol)
    expanded = Chem.AddHs(mol)
    if expanded.GetNumAtoms() > 160:
        raise WorkerError("Preview supports at most 160 atoms including hydrogens.", "unsupported_structure")
    ids = list(ids)
    source_indices = list(range(source_count))
    generated = []
    for index in range(source_count, expanded.GetNumAtoms()):
        parent = expanded.GetAtomWithIdx(index).GetNeighbors()[0].GetIdx()
        ids.append(f"{ids[parent]}:generated-H-{index}")
        source_indices.append(parent)
        generated.append(index)
    if len(set(ids)) != len(ids):
        raise WorkerError("Generated hydrogen IDs collide with saved IDs.", "invalid_atom_map")
    return expanded, ids, source_indices, generated, smiles, key


def mirrored(request) -> bool:
    """Whether the request's structure leaves a choice between mirror images open, which ``prepare_structure``
    decides by predicting one enantiomer (``workers.one_enantiomer``)."""
    from rdkit import Chem
    mol = Chem.MolFromMolBlock(request["mol_block"].split("$$$$")[0], removeHs=False, strictParsing=True)
    return bool(mol is not None and open_stereo(mol))


def checked_geometries(mol, runtime, check):
    from rdkit import Chem
    from rdkit.Chem import AllChem
    params = AllChem.ETKDGv3()
    params.randomSeed = runtime["seed"]
    params.numThreads = 1
    params.enforceChirality = True
    params.pruneRmsThresh = .25 if runtime["num_conformers"] > 1 else -1
    conformers = list(AllChem.EmbedMultipleConfs(mol, numConfs=runtime["num_conformers"], params=params))
    if not conformers:
        raise WorkerError("3D geometry generation failed.", "embedding_failed")
    mmff = AllChem.MMFFHasAllMoleculeParams(mol)
    if not mmff and not AllChem.UFFHasAllMoleculeParams(mol):
        raise WorkerError("No complete MMFF/UFF geometry parameters exist for this molecule.", "geometry_unavailable")
    properties = AllChem.MMFFGetMoleculeProperties(mol) if mmff else None
    results = []
    for conf in conformers:
        check()
        forcefield = (AllChem.MMFFGetMoleculeForceField(mol, properties, confId=conf) if mmff
                      else AllChem.UFFGetMoleculeForceField(mol, confId=conf))
        if forcefield is None or forcefield.Minimize(maxIts=runtime["max_iterations"]) != 0:
            raise WorkerError("Geometry optimization did not converge; no shifts were accepted.", "geometry_not_converged")
        energy = float(forcefield.CalcEnergy())
        positions = mol.GetConformer(conf).GetPositions().tolist()
        if not math.isfinite(energy) or any(not math.isfinite(v) for row in positions for v in row):
            raise WorkerError("Optimized geometry is nonfinite.", "invalid_geometry")
        # Preserve and verify atom/bond graph and specified stereochemistry. The
        # force field changes coordinates, never the source atom order.
        geometry = Chem.Mol(mol)
        geometry.RemoveAllConformers()
        geometry.AddConformer(Chem.Conformer(mol.GetConformer(conf)), assignId=True)
        perceived = Chem.Mol(geometry)
        Chem.AssignStereochemistryFrom3D(perceived, replaceExistingTags=True)
        if identity(perceived)[1] != identity(mol)[1]:
            raise WorkerError("Geometry changed specified stereochemistry.", "geometry_stereo_mismatch")
        results.append((geometry, energy, positions))
    return results, "MMFF94" if mmff else "UFF"


def _finite(value):
    if isinstance(value, bool) or not isinstance(value, (float, int)) or not math.isfinite(value):
        raise WorkerError("CSP5 returned a nonfinite shift or uncertainty.", "invalid_prediction")
    return float(value)


def _checker(runtime, cancel_file):
    deadline = time.monotonic() + runtime["timeout_seconds"]

    def check():
        if cancel_file and Path(cancel_file).exists():
            raise WorkerError("CSP5 prediction cancelled.", "cancelled")
        if time.monotonic() >= deadline:
            raise WorkerError("CSP5 exceeded its configured time limit.", "timeout")

    return check


def _ready(runtime, root, check):
    """The pinned files verified, downloads switched off and the thread count set: what every request needs first."""
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    if metadata.version("csp5") != VERSION:
        raise WorkerError("CSP5 package version differs from its pin.", "runtime_changed")
    import json as _json
    import tempfile as _tempfile
    cache_path = Path(_tempfile.gettempdir()) / "sh-csp5-digests-v1.json"
    disk_digests = {}
    try:
        raw_d = _json.loads(cache_path.read_text(encoding="utf-8"))
        if isinstance(raw_d, dict):
            disk_digests = raw_d
    except Exception:
        pass
    dirty = False
    for path, expected in runtime["asset_sha256"].items():
        check()
        if (path, expected) not in _CHECKED:
            full = Path(root) / path
            st = full.stat()
            dkey = f"{full}|{st.st_size}|{st.st_mtime_ns}"
            digest = disk_digests.get(dkey)
            if digest is None:
                digest = sha256(full.read_bytes()).hexdigest()
                disk_digests[dkey] = digest
                dirty = True
            if digest != expected:
                raise WorkerError("A CSP5 program or model file has changed. Reinstall Shift Happens.", "runtime_changed")
            _CHECKED.add((path, expected))
    if dirty:
        try:
            tmp = cache_path.with_name(f"{cache_path.name}.w{int(time.monotonic_ns())}.tmp")
            tmp.write_text(_json.dumps(disk_digests), encoding="utf-8")
            tmp.replace(cache_path)
        except Exception:
            pass
    # The resolver normally has a download fallback. Disable it explicitly:
    # inference is always local, and missing pinned weights must fail.
    import csp5.model_registry as registry

    def offline(*args, **kwargs):
        raise WorkerError("A CSP5 model file is missing. Reinstall Shift Happens.", "model_unavailable")

    registry.urlopen = offline
    import torch
    torch.set_num_threads(runtime["threads"])


MOST_AT_ONCE = 200    # structures in one request for many; the receipt must stay small enough to read back


def _stated(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value) and value >= 0


def predict_many(request, root, cancel_file=None):
    """Shift centres for many structures in one run, for choosing among them; not a prediction a report cites.

    CSP5 makes one force-field conformer of each itself; there is no checked geometry and no conformer averaging,
    and of the model's spread only the per-atom uncertainty is kept. A structure picked from the answer is predicted again by ``predict`` when it joins the
    compound list. A structure CSP5 cannot take is listed under ``failed`` with the reason and does not stop the rest.
    """
    from rdkit import Chem
    runtime = request["runtime"]
    check = _checker(runtime, cancel_file)
    check()
    wanted = request.get("smiles")
    if (not isinstance(wanted, list) or not wanted or len(wanted) > MOST_AT_ONCE
            or any(not isinstance(text, str) or not text or len(text) > 2000 for text in wanted)):
        raise WorkerError(f"A request for many structures holds 1 to {MOST_AT_ONCE} SMILES.", "invalid_request")
    proton = request.get("solvent_model") or MODELS["1H"]
    if proton != MODELS["1H"] and proton not in runtime.get("solvent_model_sha256", {}):
        raise WorkerError("The solvent-specific CSP5 model is missing. Reinstall Shift Happens.", "model_unavailable")
    _ready(runtime, root, check)
    from concurrent.futures import ThreadPoolExecutor
    import os
    from csp5.api import predict_mols
    from csp5._runtime import cascade_core as core
    usable, failed = [], {}
    for text in dict.fromkeys(wanted):
        mol = Chem.MolFromSmiles(text)
        refusal = ("The structure cannot be read.", "invalid_structure") if mol is None else unusable(mol)
        if refusal is None and Chem.AddHs(mol).GetNumAtoms() > 160:
            refusal = ("Preview supports at most 160 atoms including hydrogens.", "unsupported_structure")
        if refusal:
            failed[text] = refusal[0]
        else:
            usable.append(text)
    asked = [submitted_smiles(text) for text in usable]   # one enantiomer where only a mirror image is open
    predicted = {}
    print(f"Predicting CSP5 shift centres for {len(usable)} structures", flush=True)
    # Embed 3D conformers ONCE across C++ RDKit threads (GIL-free, deterministic per-molecule seed) instead of twice inside predict_smiles.
    mols_embedded, smiles_embedded = [], []
    if asked:
        norm_seed = core._normalize_random_seed(runtime["seed"])
        tasks = [(idx, smi, 20, 1, 0.0, 200, False, 0, norm_seed) for idx, smi in enumerate(asked)]
        n_threads = min(8, os.cpu_count() or 4, len(tasks))
        if n_threads > 1:
            with ThreadPoolExecutor(max_workers=n_threads) as pool:
                embed_out = list(pool.map(core._embed_worker, tasks))
        else:
            embed_out = [core._embed_worker(t) for t in tasks]
        by_idx = {}
        for status, smi, recs in embed_out:
            if status == "ok" and recs:
                for rec in recs:
                    by_idx.setdefault(int(rec["input_index"]), []).append(rec)
        for idx, smi in enumerate(asked):
            recs = by_idx.get(idx)
            if not recs:
                continue
            rec = sorted(recs, key=lambda r: r.get("conformer_rank", 0))[0]
            mol = rec["mol"]
            mol.SetProp("_Name", f"Molecule_{len(mols_embedded) + 1}")
            if not mol.HasProp("ConfId"):
                mol.SetProp("ConfId", str(rec.get("conformer_id", 0)))
            mols_embedded.append(mol)
            smiles_embedded.append(smi)
    for isotope, model in (("1H", proton), ("13C", MODELS["13C"])) if mols_embedded else ():
        check()
        answer = predict_mols(mols_embedded, smiles=smiles_embedded, nucleus=isotope, model_name=model,
                              device=runtime["device"], batch_size=64)
        rows = {}
        for row in answer.predictions.to_dict(orient="records"):
            rows.setdefault(int(row["molecule_id"]), []).append(row)
        # CSP5 numbers its records over the structures it could take, so after one it drops (water) the numbers no
        # longer give the position asked: each record is matched to the structure asked by its identity instead, in
        # order among those of one identity. Two spellings of one structure in a request (as written and canonical, both
        # predicted ahead) gave one of them both records, numbered in the other's atom order, and the other none.
        place = {}
        for position, text in enumerate(asked):
            place.setdefault(identity(Chem.MolFromSmiles(text))[0], []).append(position)
        for record in sorted(answer.molecule_records, key=lambda record: int(record.molecule_id)):
            mol = record.mol
            waiting = place.get(identity(mol)[0])
            if not waiting:
                continue   # never accept shifts for another structure than one asked for
            position = waiting.pop(0)
            text = usable[position]
            ids = [f"a{atom.GetIdx()}" if atom.GetAtomicNum() != 1 or not atom.GetDegree()
                   else f"a{atom.GetNeighbors()[0].GetIdx()}:generated-H-{atom.GetIdx()}" for atom in mol.GetAtoms()]
            entry = predicted.setdefault(text, {"molblock": Chem.MolToMolBlock(mol), "atom_ids": ids, "resonances": {}})
            if entry["atom_ids"] != ids:
                continue   # the two models must answer for the same atoms in the same order
            entry["resonances"][isotope] = [
                {"shift_ppm": _finite(row["shift_ppm"]), "atom_ids": [ids[int(row["atom_index"])]],
                 # the quantile models state an uncertainty per atom; the found / not-found rule reads it
                 **({"uncertainty_ppm": float(row["shift_std_ppm"])} if _stated(row.get("shift_std_ppm")) else {})}
                for row in rows.get(int(record.molecule_id), [])]
    for text in usable:
        if set(predicted.get(text, {}).get("resonances", {})) != {"1H", "13C"}:
            predicted.pop(text, None)
            failed[text] = "CSP5 could not make a 3D structure for it."
    check()
    return {"schema_version": 1, "status": "completed", "provider": "CSP5", "kind": "many",
            "model": f"{proton} / {MODELS['13C']}", "model_revision": VERSION, "predicted": predicted, "failed": failed}


def warm(request, root, cancel_file=None):
    """Load what every request needs (``_ready``, the CSP5 package and the 1H and 13C models, and the solvent model when
    asked for) and answer nothing else: asked as an analysis starts, so the first compound does not wait for it (11 s
    of the 20 s a crude's eleven compounds took to predict)."""
    runtime = request["runtime"]
    check = _checker(runtime, cancel_file)
    _ready(runtime, root, check)
    from csp5.api import _load_artifacts_cached, get_model_spec
    for isotope, name in [("1H", MODELS["1H"]), ("13C", MODELS["13C"])] + ([("1H", request["solvent_model"])] if request.get("solvent_model") in runtime.get("solvent_model_sha256", {}) else []):
        check()
        _load_artifacts_cached(get_model_spec(isotope, model_name=name).model_id, runtime["device"])
    return {"schema_version": 1, "status": "completed", "kind": "warm"}


def predict(request, root, cancel_file=None):
    if request.get("kind") == "many":
        return predict_many(request, root, cancel_file)
    if request.get("kind") == "warm":
        return warm(request, root, cancel_file)
    started = time.monotonic()
    runtime = request["runtime"]
    check = _checker(runtime, cancel_file)
    check()
    _ready(runtime, root, check)
    from csp5.api import predict_mols
    mol, ids, source_indices, generated, smiles, key = prepare_structure(request)
    # What CSP5 is given and must hand back: the structure as prepared, which differs from the request's (``key``,
    # kept for the receipt) only when one enantiomer was chosen for a centre the request left open.
    submitted_smiles, submitted_key = identity(mol)
    print("Preparing checked ETKDG and MMFF/UFF geometries", flush=True)
    geometries, method = checked_geometries(mol, runtime, check)
    geometry_elapsed = time.monotonic() - started
    energies = [row[1] for row in geometries]
    minimum = min(energies)
    weights = [math.exp(-(energy-minimum)/(0.00198720425864083*runtime["temperature_k"])) for energy in energies]
    denominator = sum(weights)
    weights = [value/denominator for value in weights]
    numbers = [a.GetAtomicNum() for a in mol.GetAtoms()]
    values = [{"atom_id": atom_id, "provider_index": index, "atomic_number": number, "shift_ppm": None,
               "source_atom_indices": [source_indices[index]], "generated_hydrogen": index in generated}
              for index, (atom_id, number) in enumerate(zip(ids, numbers))]
    model_receipts = {}
    conformer_shifts = [[None] * len(ids) for _ in geometries]
    print("Predicting CSP5q proton and carbon shifts with atom uncertainty", flush=True)
    inference_start = time.monotonic()
    def run_model(isotope, model_name, target):
        """One CSP5 model on every conformer: its receipt and rows keyed by (conformer, atom)."""
        predicted = predict_mols([row[0] for row in geometries], smiles=[submitted_smiles]*len(geometries),
                                 nucleus=isotope, model_name=model_name, device=runtime["device"], batch_size=16)
        if predicted.failures:
            # Never persist provider diagnostics containing molecule strings.
            raise WorkerError("CSP5 rejected one or more prepared conformers.", "prediction_failed")
        if len(predicted.molecule_records) != len(geometries):
            raise WorkerError("CSP5 changed the conformer count.", "invalid_atom_map")
        for record, (geometry, _, _) in zip(predicted.molecule_records, geometries):
            if (record.mol.GetNumAtoms() != len(ids) or [a.GetAtomicNum() for a in record.mol.GetAtoms()] != numbers
                    or identity(record.mol)[1] != submitted_key or record.mol.GetConformer().GetPositions().tolist() != geometry.GetConformer().GetPositions().tolist()):
                raise WorkerError("CSP5 changed its submitted atom map or geometry.", "invalid_atom_map")
        rows = predicted.predictions.to_dict(orient="records")
        expected_pairs = {(conf, atom) for conf in range(len(geometries)) for atom in target}
        pairs = {(int(row["molecule_id"]), int(row["atom_index"])) for row in rows}
        if pairs != expected_pairs or len(rows) != len(expected_pairs):
            raise WorkerError("CSP5 shift indices differ from the submitted atom map.", "invalid_atom_map")
        receipt = {"model_name": predicted.model_name, "model_id": predicted.model_id, "device": predicted.device}
        return receipt, {(int(row["molecule_id"]), int(row["atom_index"])): row for row in rows}

    for isotope, number in (("1H", 1), ("13C", 6)):
        check()
        target = [index for index, value in enumerate(numbers) if value == number]
        if not target:
            continue
        model_receipts[isotope], by_pair = run_model(isotope, MODELS[isotope], target)
        for atom in target:
            atoms = [by_pair[(conf, atom)] for conf in range(len(geometries))]
            centers = [_finite(row["shift_ppm"]) for row in atoms]
            deviations = [_finite(row["shift_std_ppm"]) for row in atoms]
            for conformer, shift in zip(conformer_shifts, centers):
                conformer[atom] = shift
            if any(value < 0 for value in deviations):
                raise WorkerError("CSP5 returned negative atom uncertainty.", "invalid_prediction")
            center = sum(w*x for w, x in zip(weights, centers))
            variance = sum(w*(s*s+(x-center)**2) for w, s, x in zip(weights, deviations, centers))
            quantiles = {f"shift_q{q:02d}_ppm": sum(w*_finite(row[f"shift_q{q:02d}_ppm"]) for w, row in zip(weights, atoms)) for q in (5, 10, 50, 90, 95)}
            if not quantiles["shift_q05_ppm"] <= center <= quantiles["shift_q95_ppm"]:
                raise WorkerError("CSP5 quantile bounds are inconsistent.", "invalid_prediction")
            values[atom].update({"shift_ppm": center, "uncertainty_ppm": math.sqrt(variance),
                                 "shift_std_ppm": math.sqrt(variance), **quantiles})
    solvent_model, solvent_receipt = request.get("solvent_model"), None
    protons = [index for index, value in enumerate(numbers) if value == 1]
    if solvent_model and protons:
        check()
        if solvent_model not in runtime.get("solvent_model_sha256", {}):
            raise WorkerError("The solvent-specific CSP5 model is missing. Reinstall Shift Happens.", "model_unavailable")
        print("Predicting proton shifts with the solvent-specific CSP5 model", flush=True)
        solvent_receipt, by_pair = run_model("1H", solvent_model, protons)
        for atom in protons:
            centers = [_finite(by_pair[(conf, atom)]["shift_ppm"]) for conf in range(len(geometries))]
            center = sum(w*x for w, x in zip(weights, centers))
            move = center - values[atom]["shift_ppm"]
            for conformer, shift in zip(conformer_shifts, centers):
                conformer[atom] = shift
            # The solvent model gives the centre; the generic quantile model's spread moves with it.
            values[atom].update({"generic_shift_ppm": values[atom]["shift_ppm"], "shift_ppm": center,
                                 **{name: values[atom][name] + move for name in values[atom] if name.startswith("shift_q")}})
    check()
    resonances = {isotope: [{"shift_ppm": item["shift_ppm"], "atom_ids": [item["atom_id"]],
                             "provider_indices": [item["provider_index"]], "atom_indices": [item["provider_index"]],
                             "source_atom_indices": item["source_atom_indices"],
                             "generated_hydrogen_indices": [item["provider_index"]] if item["generated_hydrogen"] else [],
                             "uncertainty_ppm": item["uncertainty_ppm"],
                             "shift_q05_ppm": item["shift_q05_ppm"], "shift_q95_ppm": item["shift_q95_ppm"],
                             "representation": "resonance-centers", "weight": 1}
                            for item in values if item["atomic_number"] == number]
                  for isotope, number in (("1H", 1), ("13C", 6))}
    limitations = list(LIMITATIONS)
    if solvent_receipt:
        limitations[2] = ("Proton shift centres come from the solvent-specific CSP5 model for the sample solvent; their "
                          "intervals are the generic CSP5q spread moved to the new centre. Carbon shifts use the generic model.")
    if sum(atom.GetFormalCharge() for atom in mol.GetAtoms()):
        limitations.append(ION_LIMITATION)
    if mirrored(request):
        limitations.append(MIRROR_ONLY)
    limitations.append("Single checked force-field conformer; no conformer averaging." if len(geometries) == 1 else
                       "Force-field Boltzmann averaging; weighted atom quantiles and mixture deviation have no independently established ensemble calibration.")
    raw = {"identity_key": key, "input_molblock_sha256": sha256(request["mol_block"].encode()).hexdigest(),
           "package_versions": {name: metadata.version(name) for name in ("csp5", "torch", "rdkit", "pandas")},
           "device": next(iter(model_receipts.values()))["device"] if model_receipts else runtime["device"],
           "index_to_atom_id": ids, "atomic_numbers": numbers, "source_atom_indices": source_indices,
           "generated_hydrogen_indices": generated, "optimized_geometry_angstrom": geometries[0][2],
           "geometry_validation": {"connectivity_preserved": True, "stereochemistry_preserved": True, "identity_key": key},
           "csp5": {"version": VERSION, "models": model_receipts, "asset_sha256": runtime["asset_sha256"],
                    "model_sha256": runtime["model_sha256"], "sample_solvent": request["solvent"],
                    "solvent_specific": bool(solvent_receipt), "solvent_model": solvent_receipt},
           "optimization": {"backend": method, "converged": True, "conformer_count": len(geometries),
                            "energies_kcal_mol": energies, "temperature_k": runtime["temperature_k"],
                            "seed": runtime["seed"]},
           "per_conformer_geometry_angstrom": [row[2] for row in geometries],
           "timings_seconds": {"geometry_and_initialization": geometry_elapsed,
                               "inference": time.monotonic()-inference_start, "total": time.monotonic()-started}}
    return {"schema_version": 1, "status": "completed", "provider": "CSP5",
            "model": (solvent_model + " + " if solvent_receipt else "") + "CSP5q-1H / CSP5q-13C",
            "model_revision": VERSION, "identity_key": key, "representation": "resonance-centers",
            "couplings": None, "couplings_complete": False, "preview": True, "per_atom_shifts": values,
            "resonances": resonances, "limitations": limitations, "raw_response": raw,
            "atom_mapping": {str(i): [source_indices[i]] for i in range(len(ids))},
            "atom_mapping_validation": "source-order-and-explicit-hydrogen-verified", "boltzmann_weights": weights,
            "per_conformer_shifts": conformer_shifts,
            "uncertainty_method": "CSP5q calibrated NMRexp-like atom quantiles; no OOD coverage guarantee"}

