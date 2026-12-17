"""Offline solution-state NMRNet inference with checked UFF geometries.

Only pinned author-released 1H/13C checkpoints and their exact scalers are
accepted. The official UniMat model runs without training or remote services.
The B/Si vocabulary is a coverage check, not evidence of benchmark accuracy.
"""
from __future__ import annotations

import argparse
from hashlib import sha256
import math
from pathlib import Path
import sys
import time

from . import MIRROR_ONLY, WorkerError, one_enantiomer, open_stereo

PROVIDER = "NMRNet"
FOLDER = "nmrnet"
SUPPORTED_ELEMENTS = frozenset({1, 5, 6, 7, 8, 9, 14, 15, 16, 17, 35, 53})
ACCURACY_CAVEAT = "Accuracy for B-containing and B + Si chemistry is not established."
LIMITATIONS = (
    ACCURACY_CAVEAT,
    "Single released cross-validation fold; no ensemble uncertainty estimate is available.",
    "One converged UFF conformer; no conformer averaging or solvent correction is performed.",
    "Shift centers only; couplings, multiplets, concentration and presence probabilities are not predicted.",
    "Element vocabulary coverage does not establish accuracy for a chemical environment.",
)


_CHECKED = set()     # (file, digest) pairs this process has already verified
_MODELS = {}         # (folder, nucleus) -> loaded model, dictionary and head name; a model holds 182 MB


def identity(mol):
    from rdkit import Chem
    graph = Chem.Mol(mol)
    for atom in graph.GetAtoms():
        atom.SetAtomMapNum(0)
    text = Chem.MolToSmiles(Chem.RemoveHs(graph), canonical=True, isomericSmiles=True)
    return sha256(("rdkit-isomeric-v1:" + text).encode()).hexdigest()


def prepare_structure(request, seed=2026):
    from rdkit import Chem
    from rdkit.Chem import AllChem
    text = request.get("mol_block")
    if not isinstance(text, str) or not text.strip() or len(text) > 1_000_000:
        raise WorkerError("A saved MOL block is required.", "invalid_structure")
    mol = Chem.MolFromMolBlock(text.split("$$$$")[0], removeHs=False, strictParsing=True)
    if mol is None or not mol.GetNumAtoms():
        raise WorkerError("The saved MOL block is invalid.", "invalid_structure")
    unsupported = sorted({a.GetSymbol() for a in mol.GetAtoms() if a.GetAtomicNum() not in SUPPORTED_ELEMENTS})
    if unsupported:
        raise WorkerError("NMRNet candidate coverage excludes " + ", ".join(unsupported) + ".", "unsupported_elements")
    if any(a.HasQuery() or not a.GetAtomicNum() for a in mol.GetAtoms()):
        raise WorkerError("Resolve query atoms before prediction.", "invalid_structure")
    if (len(Chem.GetMolFrags(mol)) != 1 or any(a.GetFormalCharge() or a.GetNumRadicalElectrons()
            or a.GetIsotope() for a in mol.GetAtoms())):
        raise WorkerError("NMRNet preview requires one neutral, closed-shell, unlabeled molecule.", "unsupported_structure")
    if mol.GetStereoGroups() or (open_stereo(mol) and one_enantiomer(mol) is None):
        raise WorkerError("Specify all stereochemistry before a single-conformer preview.", "undefined_stereo")
    key = identity(mol)
    if request.get("identity_key") != key:
        raise WorkerError("Saved identity differs from the MOL block.", "identity_mismatch")
    count = mol.GetNumAtoms()
    ids = request.get("atom_ids")
    if (not isinstance(ids, list) or len(ids) != count or len(set(ids)) != len(ids)
            or any(not isinstance(v, str) or not v or len(v) > 300 for v in ids)):
        raise WorkerError("Source atom IDs do not match MOL atom order.", "invalid_atom_map")
    if open_stereo(mol):   # a choice between mirror images only: one of them, same atom order
        mol = one_enantiomer(mol)
    mol = Chem.AddHs(mol)
    if mol.GetNumAtoms() > 256:
        raise WorkerError("NMRNet preview is limited to 256 explicit atoms.", "unsupported_structure")
    if not any(a.GetAtomicNum() in (1, 6) for a in mol.GetAtoms()):
        raise WorkerError("This structure has no proton or carbon nuclei to predict.", "unsupported_nuclei")
    ids = list(ids)
    for index in range(count, mol.GetNumAtoms()):
        parent = mol.GetAtomWithIdx(index).GetNeighbors()[0].GetIdx()
        ids.append(f"{ids[parent]}:generated-H-{index}")
    if len(ids) != len(set(ids)):
        raise WorkerError("Generated hydrogen IDs collide with source IDs.", "invalid_atom_map")
    params = AllChem.ETKDGv3()
    params.randomSeed = int(seed)
    params.numThreads = 1
    params.enforceChirality = True
    if AllChem.EmbedMolecule(mol, params) != 0:
        raise WorkerError("3D embedding failed.", "embedding_failed")
    return mol, ids, count


def mirrored(request) -> bool:
    """Whether the request's structure leaves a choice between mirror images open, which ``prepare_structure``
    decides by predicting one enantiomer (``workers.one_enantiomer``)."""
    from rdkit import Chem
    mol = Chem.MolFromMolBlock(request["mol_block"].split("$$$$")[0], removeHs=False, strictParsing=True)
    return bool(mol is not None and open_stereo(mol))


def validate_geometry(source):
    """Check Cartesian connectivity independently and stereo on the source graph.

    Boron XYZ bond-order perception can assign wrong valences. We instead
    compare independently perceived connections while retaining authenticated
    source bond orders, then reassign spatial stereochemistry on that graph.
    """
    import numpy as np
    from rdkit import Chem
    from rdkit.Chem import rdDetermineBonds
    xyz = np.asarray(source.GetConformer().GetPositions(), dtype=float)
    if xyz.shape != (source.GetNumAtoms(), 3) or not np.isfinite(xyz).all():
        raise WorkerError("Optimized geometry contains invalid coordinates.", "geometry_invalid")
    if source.GetNumAtoms() > 1:
        distances = np.linalg.norm(xyz[:, None] - xyz[None, :], axis=-1)
        distances += np.eye(len(xyz)) * 1000
        if distances.min() < .55:
            raise WorkerError("Optimized geometry contains overlapping atoms.", "geometry_invalid")
    perceived = Chem.MolFromXYZBlock(Chem.MolToXYZBlock(source))
    if perceived is None:
        raise WorkerError("Optimized XYZ could not be restored.", "geometry_invalid")
    rdDetermineBonds.DetermineConnectivity(perceived, useHueckel=False, useVdw=False)
    def edges(mol):
        return {tuple(sorted((b.GetBeginAtomIdx(), b.GetEndAtomIdx()))) for b in mol.GetBonds()}
    if edges(source) != edges(perceived):
        raise WorkerError("Geometry changed molecular connectivity.", "connectivity_changed")
    stereo = Chem.Mol(source)
    Chem.RemoveStereochemistry(stereo)
    Chem.AssignStereochemistryFrom3D(stereo, replaceExistingTags=True)
    if identity(stereo) != identity(source):
        raise WorkerError("Geometry does not preserve specified stereochemistry.", "stereochemistry_changed")
    return {"connectivity_preserved": True, "stereochemistry_preserved": True,
            "identity_key": identity(source), "method": "XYZ connectivity plus source-graph 3D stereochemistry"}


def optimize_geometry(mol, max_steps=2000):
    from rdkit.Chem import AllChem
    if not AllChem.UFFHasAllMoleculeParams(mol):
        raise WorkerError("UFF lacks parameters for this structure; provide separately qualified geometry.", "missing_forcefield_parameters")
    field = AllChem.UFFGetMoleculeForceField(mol)
    if field is None:
        raise WorkerError("UFF force field could not be created.", "missing_forcefield_parameters")
    status = field.Minimize(maxIts=int(max_steps), forceTol=1e-4, energyTol=1e-6)
    energy = float(field.CalcEnergy())
    gradient = list(field.CalcGrad())
    maximum = max(math.sqrt(sum(v * v for v in gradient[i:i+3])) for i in range(0, len(gradient), 3))
    if status != 0 or not math.isfinite(energy) or not math.isfinite(maximum) or maximum > .02:
        raise WorkerError("UFF optimization did not converge; no prediction was accepted.", "optimization_unconverged")
    check = validate_geometry(mol)
    return {"backend": "rdkit-UFF", "converged": True, "return_code": status,
            "energy_kcal_mol": energy, "max_gradient_kcal_mol_angstrom": maximum,
            "max_steps": max_steps, "force_tolerance": 1e-4, "energy_tolerance": 1e-6}, check


def digest(path):
    value = sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            value.update(chunk)
    return value.hexdigest()


def load_model(root, runtime, nucleus):
    """The released checkpoint for one nucleus as a model ready for inference on the CPU."""
    import torch
    # The folder holds only the model files of Uni-Core and NMRNet, without the three package __init__ files
    # whose imports (tokenizers, lmdb, ASE and others) serve training; the packages resolve as namespaces.
    from unicore.data.dictionary import Dictionary
    from uninmr.models.unimat import UniMatModel
    asset = runtime["models"][nucleus]
    # The file is opened memory-mapped, by PyTorch's restricted reader: a tensor is read from the file as the model
    # copies it, and the mapping ends with this call. Python's own unpickler reads the file whole, and its tensors
    # then stay in memory beside the model's copy of them for as long as the worker lives (under Python 3.13 that
    # reader's table of the file's storages is never let go): with both models loaded, 0.91 GB from a kit's files
    # (the model alone, 182 MB each; scripts/setup_nmrnet.py) and 1.63 GB from untrimmed checkpoints, against
    # 0.54 GB read this way, the shifts the same to the last digit.
    # The restricted reader makes tensors and plain values only, and the one class named here:
    # the training arguments' holder.
    with torch.serialization.safe_globals([argparse.Namespace]):
        checkpoint = torch.load(Path(root) / asset["checkpoint"], map_location="cpu", weights_only=True, mmap=True)
    args = checkpoint.get("args")
    if args is None or getattr(args, "selected_atom", None) != ("H" if nucleus == "1H" else "C"):
        raise WorkerError("Checkpoint nucleus does not match its configured task.", "wrong_checkpoint")
    if getattr(args, "global_distance", False) or getattr(args, "atom_descriptor", 0):
        raise WorkerError("This worker accepts the released molecular H/C checkpoints only.", "wrong_checkpoint")
    dictionary = Dictionary.load(str(Path(root) / runtime["dictionary"]))
    dictionary.add_symbol("[MASK]", is_special=True)
    model = UniMatModel(args, dictionary)
    head = getattr(args, "classification_head_name", "nmr_head")
    model.register_node_classification_head(head, num_classes=1, extra_dim=0)
    model.load_state_dict(checkpoint["model"], strict=True)
    return model.eval(), dictionary, head


def predict_nucleus(mol, root, runtime, nucleus, check):
    import numpy as np
    import torch
    check()
    symbol = "H" if nucleus == "1H" else "C"
    indices = [a.GetIdx() for a in mol.GetAtoms() if a.GetSymbol() == symbol]
    if not indices:
        return {}
    if (str(root), nucleus) not in _MODELS:
        _MODELS[(str(root), nucleus)] = load_model(root, runtime, nucleus)
    model, dictionary, head = _MODELS[(str(root), nucleus)]
    elements = [a.GetSymbol() for a in mol.GetAtoms()]
    if any(element not in dictionary for element in elements):
        raise WorkerError("A molecular element is absent from this checkpoint vocabulary.", "unsupported_elements")
    device = "cpu"
    tokens = torch.tensor([dictionary.bos(), *(dictionary.index(s) for s in elements), dictionary.eos()], dtype=torch.long)
    coords = np.asarray(mol.GetConformer().GetPositions(), dtype=np.float32)
    coords -= coords.mean(axis=0)
    # Exactly match the official task: special token distances are zero,
    # not distances from an artificial origin.
    distances = np.zeros((len(tokens), len(tokens)), dtype=np.float32)
    distances[1:-1, 1:-1] = np.linalg.norm(coords[:, None] - coords[None, :], axis=-1)
    positions = np.pad(coords, ((1, 1), (0, 0)))
    select = tokens.eq(dictionary.index(symbol)).long()
    with torch.inference_mode():
        output = model(select_atom=select[None].to(device), src_tokens=tokens[None].to(device),
            src_coord=torch.tensor(positions)[None].to(device),
            src_distance=torch.tensor(distances)[None].to(device),
            src_edge_type=(tokens[:, None] * len(dictionary) + tokens[None, :])[None].to(device),
            classification_head_name=head)[0]
    shifts = decode_shifts(output.cpu().float().numpy().reshape(-1), runtime["models"][nucleus]["scaler"])
    if len(shifts) != len(indices) or not np.isfinite(shifts).all():
        raise WorkerError("Model returned invalid atom-linked shifts.", "invalid_output")
    check()
    return dict(zip(indices, map(float, shifts)))


def decode_shifts(values, scaler):
    """Exact released StandardScaler affine transform; its mean and scale are pinned in the manifest."""
    import numpy as np
    mean, scale = scaler.get("mean"), scaler.get("scale")
    if (not isinstance(mean, (float, int)) or isinstance(mean, bool) or not math.isfinite(mean)
            or not isinstance(scale, (float, int)) or isinstance(scale, bool) or not math.isfinite(scale) or scale <= 0):
        raise WorkerError("The exact released target scaler is unavailable.", "invalid_scaler")
    result = np.asarray(values, dtype=np.float32).copy()
    # Match sklearn's two in-place operations and float32 rounding exactly.
    result *= scale
    result += mean
    return result


def predict(request, root, cancel_file=None):
    started = time.monotonic()
    root = Path(root)
    cfg = request.get("runtime", {})
    def check():
        if cancel_file and Path(cancel_file).exists():
            raise WorkerError("NMRNet prediction cancelled.", "cancelled")
        if time.monotonic() - started > cfg.get("timeout_seconds", 180):
            raise WorkerError("NMRNet prediction exceeded its time limit.", "timeout")
    check()
    for path, checksum in cfg["asset_sha256"].items():
        if (path, checksum) not in _CHECKED:
            try:
                changed = digest(root / path) != checksum
            except OSError:
                changed = True
            if changed:
                raise WorkerError("An NMRNet program or model file has changed. Reinstall Shift Happens.", "asset_changed")
            _CHECKED.add((path, checksum))
        check()
    if str(root / FOLDER) not in sys.path:
        sys.path.insert(0, str(root / FOLDER))
    mol, ids, source_count = prepare_structure(request, cfg.get("seed", 2026))
    embedded = time.monotonic()
    print("Optimizing checked UFF geometry for NMRNet", flush=True)
    optimization, geometry_check = optimize_geometry(mol, cfg.get("max_steps", 2000))
    optimized = time.monotonic()
    import torch
    torch.set_num_threads(cfg.get("threads", 4))
    shifts = {}
    for nucleus in ("1H", "13C"):
        print(f"Predicting {nucleus} centers with NMRNet", flush=True)
        shifts.update(predict_nucleus(mol, root, cfg, nucleus, check))
    inferred = time.monotonic()
    atoms = [{"atom_id": value, "provider_index": i, "atomic_number": mol.GetAtomWithIdx(i).GetAtomicNum(),
              "source_atom_index": i if i < source_count else None,
              "generated_hydrogen_parent": mol.GetAtomWithIdx(i).GetNeighbors()[0].GetIdx() if i >= source_count else None,
              "shift_ppm": shifts.get(i), "uncertainty_ppm": None} for i, value in enumerate(ids)]
    resonances = {}
    for nucleus, number in (("1H", 1), ("13C", 6)):
        resonances[nucleus] = [{"atom_ids": [a["atom_id"]], "provider_indices": [a["provider_index"]],
            "atom_indices": [a["source_atom_index"]] if a["source_atom_index"] is not None else [],
            "source_atom_indices": [a["source_atom_index"]] if a["source_atom_index"] is not None else [],
            "generated_hydrogen_indices": [a["provider_index"]] if a["source_atom_index"] is None else [],
            "parent_atom_indices": [a["generated_hydrogen_parent"]] if a["source_atom_index"] is None else [],
            "shift_ppm": a["shift_ppm"], "uncertainty_ppm": None, "weight": 1,
            "representation": "resonance-centers"} for a in atoms if a["atomic_number"] == number]
    return {"schema_version": 1, "status": "completed", "provider": PROVIDER,
        "identity_key": request["identity_key"], "representation": "resonance-centers",
        "couplings": None, "couplings_complete": False, "preview": True,
        "accuracy_status": "chemistry-specific accuracy not established", "accuracy_caveat": ACCURACY_CAVEAT,
        "per_atom_shifts": atoms, "resonances": resonances, "limitations": list(LIMITATIONS) + ([MIRROR_ONLY] if mirrored(request) else []),
        "atom_mapping": {"validated": True, "source_atom_count": source_count,
            "provider_to_source": [i if i < source_count else None for i in range(len(ids))],
            "index_to_atom_id": ids, "generated_hydrogens": {str(a["provider_index"]): a["generated_hydrogen_parent"]
                for a in atoms if a["source_atom_index"] is None}},
        "raw_response": {"identity_key": request["identity_key"],
            "input_molblock_sha256": sha256(request["mol_block"].encode()).hexdigest(),
            "index_to_atom_id": ids, "atomic_numbers": [a["atomic_number"] for a in atoms],
            "optimized_geometry_angstrom": mol.GetConformer().GetPositions().tolist(),
            "geometry_validation": geometry_check, "optimization": optimization,
            "nmrnet": {"source_revision": cfg["source_revision"], "weights_record": cfg["weights_record"],
                "task": "solution-state", "fold": 0, "device": "cpu", "asset_sha256": cfg["asset_sha256"],
                "requested_solvent": request["solvent"], "solvent_correction": False},
            "timings_seconds": {"embedding_and_validation": embedded-started, "optimization": optimized-embedded,
                "inference": inferred-optimized, "total": inferred-started}}}

