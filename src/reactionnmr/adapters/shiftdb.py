"""nmrshiftdb2 reference check: the pinned jars and Java runtime, the worker handoff and the checked receipt."""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import re

from .. import workers
from ..store import _io_path
from ..models import input_hash

PROVIDER = "nmrshiftdb2"
FOLDER = "shiftdb"
MANIFEST = "shiftdb.json"
STAGES = {"Looking up 1H reference environments": "Looking up proton reference environments",
          "Looking up 13C reference environments": "Looking up carbon reference environments"}
MISSING = "The reference lookup files are missing or have changed. Reinstall Shift Happens."
_DIGESTS = {}    # (file, size, modification time) -> SHA-256, so the 36 MB carbon jar is hashed once per session


class ShiftdbError(RuntimeError):
    """A bounded, actionable reference lookup failure."""


class ShiftdbCancelled(ShiftdbError):
    pass


def _pinned(files):
    """True for a non-empty map of paths inside the reference folder to SHA-256 digests."""
    return (isinstance(files, dict) and 0 < len(files) <= 120
            and all(isinstance(name, str) and name.startswith(FOLDER + "/") and ".." not in name.split("/")
                    and "\\" not in name and workers.is_digest(digest) for name, digest in files.items()))


def _validated_config(config):
    """The part of the manifest that goes into every request: the jars, the bridge and the lookup settings.

    The Java runtime differs by platform, so the manifest pins it separately (``java``, ``java_sha256``)
    and it stays out of requests; a reference check saved on one platform is then accepted on another.
    """
    try:
        result = {key: value for key, value in json.loads(json.dumps(config, allow_nan=False)).items()
                  if key not in ("java", "java_sha256")}
        dependencies, assets = result.get("dependencies"), result.get("asset_sha256")
        if (result.get("schema_version") != 2 or not _pinned(assets) or not isinstance(dependencies, list)
                or not 0 < len(dependencies) <= 80
                or not all(isinstance(name, str) and re.fullmatch(r"[A-Za-z0-9_.-]+\.jar", name) for name in dependencies)
                or not re.fullmatch(r"[0-9]{1,8}", str(result.get("database_revision", "")))
                or not isinstance(result.setdefault("stereo", True), bool)):
            raise ValueError
        required = {f"{FOLDER}/{name}" for name in ("ShiftdbBridge.class", "predictorh.jar", "predictorc.jar", *dependencies)}
        if not required <= set(assets):
            raise ValueError
        result["timeout_seconds"] = workers.setting(result, "timeout_seconds", 90, 1, 600)
        return result
    except (TypeError, ValueError, AttributeError, workers.WorkerError):
        raise ShiftdbError(MISSING) from None


def shiftdb_runtime_status(settings=None):
    try:
        adapter = ShiftdbAdapter()
        if not all(_io_path(adapter.root / name).is_file() for name in adapter.files):
            raise ShiftdbError(MISSING)
        return {"available": True, "reason": "nmrshiftdb2 reference data and its Java runtime are installed.",
                "database_revision": adapter.config["database_revision"]}
    except ShiftdbError as error:
        return {"available": False, "reason": str(error)}


def prepare_request(molecule, solvent, config):
    from rdkit import Chem
    from .structures import normalize_structure

    text = molecule.get("molblock", molecule.get("mol_block"))
    if not isinstance(text, str) or not text.strip() or len(text) > 1_000_000:
        raise ShiftdbError("A saved molecular MOL block is required for reference lookup.")
    mol = Chem.MolFromMolBlock(text.split("$$$$")[0], removeHs=False, strictParsing=True)
    if mol is None or not mol.GetNumAtoms() or mol.GetNumAtoms() > 300:
        raise ShiftdbError("The saved molecular structure is invalid or too large for reference lookup.")
    if any(a.HasQuery() or a.GetAtomicNum() == 0 or a.GetNumRadicalElectrons() for a in mol.GetAtoms()):
        raise ShiftdbError("Resolve query atoms, abbreviations and radicals before reference lookup.")
    if len(Chem.GetMolFrags(mol)) != 1 or mol.GetStereoGroups() or any(a.GetIsotope() for a in mol.GetAtoms()):
        raise ShiftdbError("Reference lookup requires one connected structure without enhanced stereo groups or isotope labels.")
    if normalize_structure(text, format="mol").identity_key != molecule.get("identity_key"):
        raise ShiftdbError("Saved molecular identity does not match its source MOL block.")
    atom_ids = molecule.get("atom_ids", [f"atom-{i}" for i in range(mol.GetNumAtoms())])
    if not isinstance(atom_ids, list) or len(atom_ids) != mol.GetNumAtoms() or any(
        not isinstance(v, str) or not v or len(v) > 300 for v in atom_ids) or len(set(atom_ids)) != len(atom_ids):
        raise ShiftdbError("Source atom IDs must be unique and match the saved MOL block order.")
    expanded = Chem.AddHs(mol)
    if expanded.GetNumAtoms() > 500:
        raise ShiftdbError("Reference lookup is limited to 500 explicit atoms.")
    all_ids = list(atom_ids)
    for index in range(mol.GetNumAtoms(), expanded.GetNumAtoms()):
        parent = expanded.GetAtomWithIdx(index).GetNeighbors()[0].GetIdx()
        all_ids.append(f"{all_ids[parent]}:generated-H-{index}")
    if len(set(all_ids)) != len(all_ids):
        raise ShiftdbError("Generated hydrogen IDs collide with source atom IDs.")
    return {"schema_version": 1, "mol_block": text, "atom_ids": atom_ids,
            "identity_key": molecule["identity_key"], "solvent": solvent, "runtime": config}, {
                "atom_ids": all_ids, "atomic_numbers": [a.GetAtomicNum() for a in expanded.GetAtoms()]}


class ShiftdbAdapter:
    """``root`` is the folder holding ``shiftdb.json`` and the files it lists; the installed one unless given.

    Given a ``config`` (a saved request's runtime, or a test's), the Java runtime is still read from the
    folder's own manifest, since no request carries it.
    """

    def __init__(self, config=None, root=None):
        try:
            self.root = Path(root) if root else workers.runtime_root()
            manifest = workers.manifest(_io_path(self.root / MANIFEST))
            self.config = _validated_config(config if config is not None else manifest)
            self.files = {**self.config["asset_sha256"], **manifest["java_sha256"]}
            if not _pinned(manifest["java_sha256"]) or manifest.get("java") not in manifest["java_sha256"]:
                raise ValueError
        except (workers.WorkerError, KeyError, TypeError, ValueError):
            raise ShiftdbError(MISSING) from None

    def prepare(self, molecule, solvent):
        request, expected = prepare_request(molecule, solvent, self.config)
        return request, expected, input_hash({"workflow": "nmrshiftdb2-local-reference-v2", "request": request})

    def validate_assets(self, cancelled):
        for name, expected in self.files.items():
            if cancelled.is_set():
                raise ShiftdbCancelled("Reference lookup cancelled.")
            path = _io_path(self.root / name)
            try:
                state = path.stat()
                key = (str(path), state.st_size, state.st_mtime_ns)
                if key not in _DIGESTS:
                    _DIGESTS[key] = workers.digest_file(path, cancelled)
            except workers.WorkerCancelled:
                raise ShiftdbCancelled("Reference lookup cancelled.") from None
            except (OSError, workers.WorkerError):
                raise ShiftdbError(MISSING) from None
            if _DIGESTS[key] != expected:
                raise ShiftdbError(MISSING)

    def warm(self, solvent, cancelled):
        """Start the worker and its Java bridges (``workers.shiftdb.warm``) before the first compound asks for them."""
        import tempfile
        self.validate_assets(cancelled)
        with tempfile.TemporaryDirectory(prefix="shift-happens-warm-") as folder:
            workers.run("shiftdb", self.root, {"schema_version": 1, "kind": "warm", "runtime": self.config},
                        _io_path(Path(folder) / "warm"), cancelled, self.config["timeout_seconds"])

    def run(self, request, expected, directory, cancelled, progress=None):
        if request.get("runtime") != self.config:
            raise ShiftdbError("This saved request was made with other reference files; look the compound up again.")
        from ..processing import normalize_solvent
        self.validate_assets(cancelled)
        # The worker knows a solvent by the app's own name for it ("chloroform" for a sample recorded as "CDCl3").
        asked = dict(request, solvent=normalize_solvent(request.get("solvent")))
        try:
            result = workers.run("shiftdb", self.root, asked, _io_path(Path(directory)), cancelled,
                                 self.config["timeout_seconds"], STAGES, progress)
        except workers.WorkerCancelled:
            raise ShiftdbCancelled("Reference lookup cancelled; no result was saved.") from None
        except workers.WorkerError as error:
            raise ShiftdbError(f"{error} ({error.code})") from None
        self.validate_result(result, request, expected)
        return result

    def validate_result(self, result, request, expected):
        def require(condition):
            if not condition:
                raise ShiftdbError("Reference receipt failed identity, atom mapping, shift statistics or pinned provenance validation.")

        def number(value):
            return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)

        require(isinstance(result, dict) and result.get("schema_version") == 1 and result.get("provider") == PROVIDER
                and result.get("status") == "completed" and result.get("identity_key") == request["identity_key"])
        require(result.get("representation") == "resonance-centers" and result.get("couplings") is None
                and result.get("couplings_complete") is False and result.get("preview") is True)
        raw = result.get("raw_response", {})
        require(isinstance(raw, dict) and raw.get("identity_key") == request["identity_key"]
                and raw.get("input_molblock_sha256") == hashlib.sha256(request["mol_block"].encode()).hexdigest()
                and raw.get("index_to_atom_id") == expected["atom_ids"] and raw.get("atomic_numbers") == expected["atomic_numbers"])
        reference = raw.get("reference", {})
        require(isinstance(reference, dict) and reference.get("asset_sha256") == self.config["asset_sha256"]
                and reference.get("database_revision") == self.config["database_revision"]
                and reference.get("stereo_requested") == self.config["stereo"])
        shifts = result.get("per_atom_shifts")
        require(isinstance(shifts, list) and len(shifts) == len(expected["atom_ids"]))
        centers = {"1H": [], "13C": []}
        missing = []
        for i, (atom_id, atomic_number) in enumerate(zip(expected["atom_ids"], expected["atomic_numbers"])):
            item = shifts[i]
            require(isinstance(item, dict) and item.get("atom_id") == atom_id and item.get("provider_index") == i
                    and item.get("atomic_number") == atomic_number)
            shift = item.get("shift_ppm")
            if atomic_number not in (1, 6):
                require(shift is None)
                continue
            isotope = "1H" if atomic_number == 1 else "13C"
            if shift is None:
                missing.append((atom_id, i, isotope))
                continue
            limits, detail = item.get("ppm_range"), item.get("reference_details", {})
            require(number(shift) and isinstance(limits, list) and len(limits) == 2 and all(number(v) for v in limits)
                    and limits[0] <= shift <= limits[1])
            require(isinstance(detail, dict) and detail.get("range_type") == "observed-reference-range"
                    and detail.get("std_ppm") is None
                    and isinstance(detail.get("sphere_depth"), int) and not isinstance(detail["sphere_depth"], bool)
                    and 1 <= detail["sphere_depth"] <= 6 and isinstance(detail.get("sample_count"), int)
                    and not isinstance(detail["sample_count"], bool) and detail["sample_count"] > 0
                    and isinstance(detail.get("stereo_used"), bool) and isinstance(detail.get("hose_code"), str)
                    and 0 < len(detail["hose_code"]) <= 10000)
            centers[isotope].append(item)
        resonances = result.get("resonances")
        require(isinstance(resonances, dict) and set(resonances) == {"1H", "13C"})
        for isotope, items in centers.items():
            rows = resonances[isotope]
            require(isinstance(rows, list) and len(rows) == len(items))
            for row, item in zip(rows, items):
                require(isinstance(row, dict) and row.get("atom_ids") == [item["atom_id"]]
                        and row.get("provider_indices") == [item["provider_index"]] and row.get("shift_ppm") == item["shift_ppm"]
                        and row.get("ppm_range") == item["ppm_range"] and row.get("reference_details") == item["reference_details"]
                        and row.get("representation") == "resonance-centers")
        omitted = result.get("missing_references")
        require(isinstance(omitted, list) and all(isinstance(v, dict) for v in omitted)
                and [(v.get("atom_id"), v.get("provider_index"), v.get("nucleus")) for v in omitted] == missing)
        timings = raw.get("timings_seconds", {})
        require(isinstance(timings, dict) and set(timings) >= {"1H", "13C", "total"}
                and all(number(v) and v >= 0 for v in timings.values()))
        require(isinstance(result.get("limitations"), list) and bool(result["limitations"]))
