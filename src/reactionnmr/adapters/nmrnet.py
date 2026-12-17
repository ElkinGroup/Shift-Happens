"""NMRNet prediction for boron compounds: the pinned model files, the worker handoff and the checked receipt."""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import re

from .structures import normalize_structure
from .. import workers
from ..models import input_hash
from ..store import _io_path


PROVIDER = "NMRNet"
FOLDER = "nmrnet"
MANIFEST = "nmrnet.json"
SUPPORTED_ELEMENTS = frozenset({1, 5, 6, 7, 8, 9, 14, 15, 16, 17, 35, 53})
ACCURACY_CAVEAT = "Accuracy for B-containing and B + Si chemistry is not established."
STAGES = {"Optimizing checked UFF geometry for NMRNet": "Preparing a checked 3D geometry",
          "Predicting 1H centers with NMRNet": "Predicting proton shifts with NMRNet",
          "Predicting 13C centers with NMRNet": "Predicting carbon shifts with NMRNet"}
MISSING = "The NMRNet model files are missing or have changed. Reinstall Shift Happens."
_DIGESTS = {}    # (file, size, modification time) -> SHA-256, so a 571 MB checkpoint is hashed once per session


class NMRNetError(RuntimeError):
    pass


class NMRNetCancelled(NMRNetError):
    pass


def _validated_config(config):
    """The manifest setup writes beside the model files: every file by its path under the root, with its hash."""
    try:
        cfg = json.loads(json.dumps(config, allow_nan=False))
        assets, models = cfg.get("asset_sha256"), cfg.get("models")
        if (cfg.get("schema_version") != 2 or cfg.get("device") != "cpu" or cfg.get("weights_record") != "19142375"
                or not re.fullmatch("[a-f0-9]{40}", str(cfg.get("source_revision", "")))
                or not isinstance(assets, dict) or not 0 < len(assets) <= 300
                or not all(isinstance(name, str) and name.startswith(FOLDER + "/") and ".." not in name.split("/")
                           and "\\" not in name and workers.is_digest(digest) for name, digest in assets.items())
                or not isinstance(models, dict) or set(models) != {"1H", "13C"}):
            raise ValueError
        required = {cfg.get("dictionary")}
        for row in models.values():
            scaler = row.get("scaler") if isinstance(row, dict) and set(row) == {"checkpoint", "scaler"} else None
            if (not isinstance(scaler, dict) or set(scaler) != {"mean", "scale"}
                    or not all(isinstance(value, float) and math.isfinite(value) for value in scaler.values()) or scaler["scale"] <= 0):
                raise ValueError
            required.add(row["checkpoint"])
        if not required <= assets.keys():
            raise ValueError
        for name, default, lower, upper in (("timeout_seconds", 180, 1, 3600), ("max_steps", 2000, 1, 10000),
                                            ("seed", 2026, 0, 2147483647), ("threads", 4, 1, 32)):
            cfg[name] = workers.setting(cfg, name, default, lower, upper, name != "timeout_seconds")
        return cfg
    except (TypeError, ValueError, AttributeError, workers.WorkerError):
        raise NMRNetError(MISSING) from None


def nmrnet_runtime_status(settings=None):
    try:
        adapter = NMRNetAdapter()
        if not all(_io_path(adapter.root / name).is_file() for name in adapter.config["asset_sha256"]):
            raise NMRNetError(MISSING)
        return {"available": True, "provider": PROVIDER, "reason": "NMRNet proton and carbon models are installed.",
                "supported_elements": sorted(SUPPORTED_ELEMENTS), "accuracy_status": "not established for B or B + Si",
                "accuracy_caveat": ACCURACY_CAVEAT}
    except NMRNetError as error:
        return {"available": False, "provider": PROVIDER, "reason": str(error), "accuracy_caveat": ACCURACY_CAVEAT}


def prepare_nmrnet_request(molecule, solvent, config):
    from rdkit import Chem
    text = molecule.get("molblock", molecule.get("mol_block"))
    if not isinstance(text, str) or not text.strip() or len(text) > 1_000_000:
        raise NMRNetError("A saved MOL block is required for NMRNet.")
    mol = Chem.MolFromMolBlock(text.split("$$$$")[0], removeHs=False, strictParsing=True)
    if mol is None or not mol.GetNumAtoms():
        raise NMRNetError("The saved MOL block could not be restored.")
    unsupported = sorted({a.GetSymbol() for a in mol.GetAtoms() if a.GetAtomicNum() not in SUPPORTED_ELEMENTS})
    if unsupported:
        raise NMRNetError("NMRNet candidate coverage excludes " + ", ".join(unsupported) + ".")
    if (len(Chem.GetMolFrags(mol)) != 1 or any(a.HasQuery() or a.GetFormalCharge()
            or a.GetNumRadicalElectrons() or a.GetIsotope() for a in mol.GetAtoms())):
        raise NMRNetError("NMRNet preview requires one neutral, closed-shell, unlabeled molecule.")
    if mol.GetStereoGroups() or (workers.open_stereo(mol) and workers.one_enantiomer(mol) is None):
        raise NMRNetError("Specify stereochemistry before a single-conformer NMRNet preview.")
    normalized = normalize_structure(text, format="mol")
    if normalized.identity_key != molecule.get("identity_key"):
        raise NMRNetError("Saved identity differs from the MOL block.")
    built = normalized.identity_key
    if workers.open_stereo(mol):   # only a choice between mirror images is left: the worker builds the one taken here
        built = normalize_structure(Chem.MolToSmiles(workers.one_enantiomer(mol))).identity_key
    count = mol.GetNumAtoms()
    ids = molecule.get("atom_ids", [f"atom-{i}" for i in range(count)])
    if (not isinstance(ids, list) or len(ids) != count or any(not isinstance(v, str) or not v or len(v) > 300 for v in ids)
            or len(set(ids)) != count):
        raise NMRNetError("Source atom IDs must be unique and match MOL atom order.")
    expanded = Chem.AddHs(mol)
    if expanded.GetNumAtoms() > 256:
        raise NMRNetError("NMRNet preview is limited to 256 explicit atoms.")
    if not any(a.GetAtomicNum() in (1, 6) for a in expanded.GetAtoms()):
        raise NMRNetError("This structure has no proton or carbon nuclei to predict.")
    all_ids = list(ids)
    parents = {}
    for index in range(count, expanded.GetNumAtoms()):
        parent = expanded.GetAtomWithIdx(index).GetNeighbors()[0].GetIdx()
        parents[str(index)] = parent
        all_ids.append(f"{ids[parent]}:generated-H-{index}")
    if len(set(all_ids)) != len(all_ids):
        raise NMRNetError("Generated hydrogen IDs collide with source IDs.")
    if not isinstance(solvent, str) or not solvent or len(solvent) > 100:
        raise NMRNetError("Record the selected solvent; NMRNet applies no solvent correction.")
    return {"schema_version": 1, "mol_block": text, "identity_key": normalized.identity_key,
            "atom_ids": ids, "solvent": solvent, "runtime": config}, {
        "atom_ids": all_ids, "atomic_numbers": [a.GetAtomicNum() for a in expanded.GetAtoms()],
        "source_atom_count": count, "generated_hydrogens": parents, "built_identity_key": built}


class NMRNetAdapter:
    """``root`` is the folder holding ``nmrnet.json`` and the files it lists; the installed one unless given."""

    def __init__(self, config=None, root=None):
        try:
            self.root = Path(root) if root else workers.runtime_root()
            self.config = _validated_config(config if config is not None else workers.manifest(_io_path(self.root / MANIFEST)))
        except workers.WorkerError:
            raise NMRNetError(MISSING) from None

    def prepare(self, molecule, solvent):
        request, expected = prepare_nmrnet_request(molecule, solvent, self.config)
        return request, expected, input_hash({"workflow": "checked-uff-nmrnet-v2", "request": request})

    def validate_assets(self, cancelled):
        for name, expected in self.config["asset_sha256"].items():
            if cancelled.is_set():
                raise NMRNetCancelled("NMRNet prediction cancelled.")
            path = _io_path(self.root / name)
            try:
                state = path.stat()
                key = (str(path), state.st_size, state.st_mtime_ns)
                if key not in _DIGESTS:
                    _DIGESTS[key] = workers.digest_file(path, cancelled)
            except workers.WorkerCancelled:
                raise NMRNetCancelled("NMRNet prediction cancelled.") from None
            except (OSError, workers.WorkerError):
                raise NMRNetError(MISSING) from None
            if _DIGESTS[key] != expected:
                raise NMRNetError(MISSING)

    def run(self, request, expected, directory, cancelled, progress=None):
        if request.get("runtime") != self.config:
            raise NMRNetError("This saved request was made with other NMRNet model files; predict the compound again.")
        self.validate_assets(cancelled)
        try:
            result = workers.run("nmrnet", self.root, request, _io_path(Path(directory)), cancelled,
                                 self.config["timeout_seconds"], STAGES, progress)
        except workers.WorkerCancelled:
            raise NMRNetCancelled("NMRNet prediction cancelled; no result was saved.") from None
        except workers.WorkerError as error:
            raise NMRNetError(f"{error} ({error.code})") from None
        self.validate_result(result, request, expected)
        return result

    def validate_result(self, result, request, expected):
        def require(value):
            if not value:
                raise NMRNetError("NMRNet receipt failed atom mapping, geometry, accuracy or provenance validation.")
        def finite(value):
            return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)
        require(isinstance(result, dict) and result.get("schema_version") == 1 and result.get("provider") == PROVIDER
                and result.get("status") == "completed" and result.get("identity_key") == request["identity_key"])
        require(result.get("representation") == "resonance-centers" and result.get("preview") is True
                and result.get("couplings") is None and result.get("couplings_complete") is False)
        require(result.get("accuracy_caveat") == ACCURACY_CAVEAT
                and result.get("accuracy_status") == "chemistry-specific accuracy not established")
        raw = result.get("raw_response", {})
        require(isinstance(raw, dict) and raw.get("identity_key") == request["identity_key"]
                and raw.get("input_molblock_sha256") == hashlib.sha256(request["mol_block"].encode()).hexdigest()
                and raw.get("index_to_atom_id") == expected["atom_ids"] and raw.get("atomic_numbers") == expected["atomic_numbers"])
        require(all(isinstance(value, int) and not isinstance(value, bool) for value in raw["atomic_numbers"]))
        atoms = result.get("per_atom_shifts")
        require(isinstance(atoms, list) and len(atoms) == len(expected["atom_ids"]))
        count = expected["source_atom_count"]
        for index, (atom_id, number) in enumerate(zip(expected["atom_ids"], expected["atomic_numbers"])):
            row = atoms[index]
            require(isinstance(row, dict) and row.get("provider_index") == index and row.get("atom_id") == atom_id
                    and row.get("atomic_number") == number and row.get("uncertainty_ppm") is None
                    and row.get("source_atom_index") == (index if index < count else None))
            require(type(row["provider_index"]) is int and type(row["atomic_number"]) is int)
            if index < count:
                require(type(row["source_atom_index"]) is int)
            require(finite(row.get("shift_ppm")) if number in (1, 6) else row.get("shift_ppm") is None)
            if index >= count:
                require(row.get("generated_hydrogen_parent") == expected["generated_hydrogens"][str(index)])
        mapping = result.get("atom_mapping", {})
        require(isinstance(mapping, dict) and mapping.get("validated") is True and mapping.get("source_atom_count") == count
                and mapping.get("provider_to_source") == [i if i < count else None for i in range(len(atoms))]
                and mapping.get("generated_hydrogens") == expected["generated_hydrogens"]
                and mapping.get("index_to_atom_id") == expected["atom_ids"])
        resonances = result.get("resonances", {})
        require(isinstance(resonances, dict) and set(resonances) == {"1H", "13C"})
        for nucleus, number in (("1H", 1), ("13C", 6)):
            selected = [a for a in atoms if a["atomic_number"] == number]
            rows = resonances[nucleus]
            require(isinstance(rows, list) and len(rows) == len(selected))
            for row, atom in zip(rows, selected):
                require(isinstance(row, dict) and row.get("atom_ids") == [atom["atom_id"]]
                        and row.get("provider_indices") == [atom["provider_index"]] and row.get("shift_ppm") == atom["shift_ppm"]
                        and row.get("representation") == "resonance-centers" and row.get("uncertainty_ppm") is None)
                require(row.get("source_atom_indices") == ([atom["source_atom_index"]] if atom["source_atom_index"] is not None else []))
                require(row.get("atom_indices") == row["source_atom_indices"]
                        and row.get("generated_hydrogen_indices") == ([atom["provider_index"]] if atom["source_atom_index"] is None else [])
                        and row.get("parent_atom_indices") == ([atom["generated_hydrogen_parent"]] if atom["source_atom_index"] is None else []))
        geometry = raw.get("optimized_geometry_angstrom")
        require(isinstance(geometry, list) and len(geometry) == len(atoms)
                and all(isinstance(row, list) and len(row) == 3 and all(finite(v) for v in row) for row in geometry))
        check = raw.get("geometry_validation", {})
        require(isinstance(check, dict) and check.get("connectivity_preserved") is True
                and check.get("stereochemistry_preserved") is True and check.get("identity_key") == expected["built_identity_key"])
        optimization = raw.get("optimization", {})
        require(isinstance(optimization, dict) and optimization.get("backend") == "rdkit-UFF"
                and optimization.get("converged") is True and optimization.get("return_code") == 0
                and type(optimization.get("return_code")) is int
                and optimization.get("max_steps") == self.config["max_steps"]
                and finite(optimization.get("energy_kcal_mol"))
                and finite(optimization.get("max_gradient_kcal_mol_angstrom"))
                and 0 <= optimization["max_gradient_kcal_mol_angstrom"] <= .02)
        model = raw.get("nmrnet", {})
        require(isinstance(model, dict) and model.get("source_revision") == self.config["source_revision"]
                and model.get("weights_record") == self.config["weights_record"] and model.get("fold") == 0
                and model.get("task") == "solution-state" and model.get("asset_sha256") == self.config["asset_sha256"]
                and model.get("requested_solvent") == request["solvent"] and model.get("solvent_correction") is False)
        require(isinstance(result.get("limitations"), list) and ACCURACY_CAVEAT in result["limitations"])
        timings = raw.get("timings_seconds", {})
        require(isinstance(timings, dict) and set(timings) >= {"embedding_and_validation", "optimization", "inference", "total"}
                and all(finite(value) and value >= 0 for value in timings.values()))
