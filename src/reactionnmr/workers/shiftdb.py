"""Offline nmrshiftdb2 reference lookup through its unmodified Java predictor.

The worker process owns Java; the jars and the Java runtime come from the prediction folder. No
structure is sent to a server. Observed reference minima/maxima are not calibrated uncertainty intervals.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import time

from . import WorkerError, read_json

PROVIDER = "nmrshiftdb2"
FOLDER = "shiftdb"
MANIFEST = "shiftdb.json"
SOLVENT_NAMES = {"chloroform": "Chloroform-D1 (CDCl3)",
                 "methanol": "Methanol-D4 (CD3OD)",
                 "dimethylsulfoxide": "Dimethylsulphoxide-D6 (DMSO-D6, C2D6SO)"}


_CHECKED = set()     # (file, digest) pairs this process has already verified
_JAVA = {}           # atomic number -> the running Java bridge that holds that nucleus's reference tables


def digest(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            value.update(chunk)
    return value.hexdigest()


def prepare_structure(request):
    """Expand Hs without reordering source atoms; prepare stereo-aware 2D MOL."""
    from rdkit import Chem
    from rdkit.Chem import rdDepictor

    text = request.get("mol_block")
    if not isinstance(text, str) or not text.strip() or len(text) > 1_000_000:
        raise WorkerError("A bounded saved MOL block is required.", "invalid_request")
    mol = Chem.MolFromMolBlock(text.split("$$$$")[0], removeHs=False, strictParsing=True)
    if mol is None or not mol.GetNumAtoms() or mol.GetNumAtoms() > 300:
        raise WorkerError("The saved molecular structure is invalid or too large.", "invalid_structure")
    if any(a.HasQuery() or a.GetAtomicNum() == 0 or a.GetNumRadicalElectrons() for a in mol.GetAtoms()):
        raise WorkerError("Resolve query atoms, abbreviations and radicals before reference lookup.", "unsupported_structure")
    if len(Chem.GetMolFrags(mol)) != 1:
        raise WorkerError("Reference lookup requires one connected candidate structure.", "unsupported_structure")
    if mol.GetStereoGroups() or any(a.GetIsotope() for a in mol.GetAtoms()):
        raise WorkerError("Resolve enhanced stereo groups and isotope labels before this local reference lookup.", "unsupported_structure")
    graph = Chem.Mol(mol)
    for atom in graph.GetAtoms():
        atom.SetAtomMapNum(0)
    identity_text = Chem.MolToSmiles(Chem.RemoveHs(graph), canonical=True, isomericSmiles=True)
    identity = hashlib.sha256(("rdkit-isomeric-v1:" + identity_text).encode()).hexdigest()
    if identity != request.get("identity_key"):
        raise WorkerError("Saved molecular identity does not match its source MOL block.", "identity_mismatch")
    source_ids = request.get("atom_ids")
    if not isinstance(source_ids, list) or len(source_ids) != mol.GetNumAtoms() or len(set(source_ids)) != len(source_ids):
        raise WorkerError("Source atom IDs must match the saved MOL block order.", "invalid_atom_mapping")
    expanded = Chem.AddHs(mol)
    if expanded.GetNumAtoms() > 500:
        raise WorkerError("Reference lookup is limited to 500 explicit atoms.", "unsupported_structure")
    atom_ids = list(source_ids)
    for index in range(mol.GetNumAtoms(), expanded.GetNumAtoms()):
        parent = expanded.GetAtomWithIdx(index).GetNeighbors()[0].GetIdx()
        atom_ids.append(f"{atom_ids[parent]}:generated-H-{index}")
    if len(set(atom_ids)) != len(atom_ids):
        raise WorkerError("Generated hydrogen IDs collide with source atom IDs.", "invalid_atom_mapping")
    # 2D coordinates are required by upstream stereo-aware HOSE codes. This
    # operation changes drawing coordinates only, not chemistry or atom order.
    rdDepictor.Compute2DCoords(expanded)
    atomic_numbers = [atom.GetAtomicNum() for atom in expanded.GetAtoms()]
    bonds = sorted(sorted([bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()]) for bond in expanded.GetBonds())
    return expanded, atom_ids, atomic_numbers, bonds


def validate_java_output(value, number, atomic_numbers, bonds):
    if not isinstance(value, dict) or value.get("atomic_numbers") != atomic_numbers:
        raise WorkerError("Java atom order differs from the saved structure.", "invalid_atom_mapping")
    if sorted(sorted(v) for v in value.get("bonds", [])) != bonds:
        raise WorkerError("Java connectivity differs from the saved structure.", "invalid_atom_mapping")
    rows = value.get("references")
    expected = [i for i, atom in enumerate(atomic_numbers) if atom == number]
    if not isinstance(rows, list) or [v.get("provider_index") for v in rows] != expected:
        raise WorkerError("The reference receipt omitted or reordered nuclear environments.", "invalid_atom_mapping")
    for row in rows:
        if row.get("matched") is False:
            continue
        values = [row.get(name) for name in ("min_ppm", "mean_ppm", "max_ppm")]
        if row.get("matched") is not True or any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) for v in values):
            raise WorkerError("The reference receipt has invalid shift statistics.", "invalid_result")
        if not values[0] <= values[1] <= values[2]:
            raise WorkerError("The reference receipt has inconsistent shift ranges.", "invalid_result")
        if not isinstance(row.get("sphere_depth"), int) or not 1 <= row["sphere_depth"] <= 6:
            raise WorkerError("The reference receipt has invalid HOSE depth.", "invalid_result")
        if not isinstance(row.get("sample_count"), int) or isinstance(row["sample_count"], bool) or row["sample_count"] < 1:
            raise WorkerError("The reference receipt has invalid reference counts.", "invalid_result")
        if not isinstance(row.get("stereo_used"), bool) or not isinstance(row.get("hose_code"), str):
            raise WorkerError("The reference receipt has invalid environmental provenance.", "invalid_result")
    return rows


def bridge(java, jars, config, number):
    """The running Java bridge for one nucleus, started if there is none; it lives as long as this worker."""
    child = _JAVA.get(number)
    if child is None or child.poll() is not None:
        predictor = jars / ("predictorh.jar" if number == 1 else "predictorc.jar")
        classpath = os.pathsep.join([str(predictor), *[str(jars / name) for name in config["dependencies"]], str(jars)])
        options = {"creationflags": subprocess.CREATE_NO_WINDOW} if os.name == "nt" else {}
        # The heap's cap by what the table needs. The 13C table (140 MB of text in its jar) takes about 0.45 GB of
        # Java's memory: under a 256 MB cap the bridge fails, under 384 MB it answers 2 to 8 times slower. The 1H
        # table (23 MB) runs in 256 MB; under 768 MB Java kept its garbage instead, and the 1H bridge held 0.40 GB
        # where it holds 0.23 GB so. The serial collector: the parallel one starts a thread per processor, for a
        # heap this small (the same answers for 13 compounds under every setting that ran).
        heap = "-Xmx256m" if number == 1 else "-Xmx768m"
        try:
            child = subprocess.Popen([str(java), heap, "-XX:+UseSerialGC", "-Dfile.encoding=UTF-8", "-classpath", classpath, "ShiftdbBridge"],
                                     stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                     text=True, encoding="utf-8", shell=False, **options)
        except OSError:
            raise WorkerError("The reference lookup program could not start. Reinstall Shift Happens.", "runtime_missing") from None
        _JAVA[number] = child
    return child


def java_path(path):
    """A path as Java accepts it: without the Windows long-path prefix, which Java adds itself when needed."""
    text = str(path)
    if text.startswith("\\\\?\\UNC\\"):
        return "\\\\" + text[8:]
    return text[4:] if text.startswith("\\\\?\\") else text


def run_java(java, jars, config, mol_path, number, solvent, stereo, stop, directory):
    """One lookup through the bridge: a request line in, the answer as a file beside the request."""
    child = bridge(java, jars, config, number)
    output = directory / f"java-{number}.json"
    failed = output.with_name(output.name + ".failed")
    try:
        child.stdin.write("\t".join([java_path(mol_path), str(number), solvent, str(stereo).lower(), java_path(output)]) + "\n")
        child.stdin.flush()
        while not output.is_file():
            if failed.is_file():
                raise WorkerError("The reference lookup program failed for this compound.", "reference_lookup_failed")
            if child.poll() is not None:
                raise WorkerError("The reference lookup program stopped before it answered.", "reference_lookup_failed")
            stop()
            time.sleep(.005)
    except BaseException as error:
        if not (isinstance(error, WorkerError) and failed.is_file()):     # a refused compound leaves the bridge usable
            child.kill()
            _JAVA.pop(number, None)
        if isinstance(error, OSError):
            raise WorkerError("The reference lookup program stopped before it answered.", "reference_lookup_failed") from None
        raise
    if output.stat().st_size > 4_000_000:
        raise WorkerError("Reference lookup receipt is too large.", "invalid_result")
    return read_json(output)


def warm(root, cfg, java, java_files, stop, directory):
    """The checks every request makes first and both Java bridges started, each with its tables read by one lookup
    of methane, answered and set aside: asked as an analysis starts, so the first compound does not wait for them
    (4.5 s of a crude's first lookup)."""
    from rdkit import Chem
    for path, expected in {**cfg["asset_sha256"], **java_files}.items():
        if (path, expected) not in _CHECKED:
            try:
                changed = digest(root / path) != expected
            except OSError:
                changed = True
            if changed:
                raise WorkerError("A reference lookup file has changed. Reinstall Shift Happens.", "checksum_mismatch")
            _CHECKED.add((path, expected))
        stop()
    directory.mkdir(parents=True, exist_ok=True)
    mol_path = directory / "warm.mol"
    Chem.MolToMolFile(Chem.AddHs(Chem.MolFromSmiles("C")), str(mol_path), forceV3000=False)
    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(lambda number: run_java(java, root / FOLDER, cfg, mol_path, number, "Unreported", cfg["stereo"], stop, directory), (1, 6)))
    return {"schema_version": 1, "status": "completed", "kind": "warm"}


def predict(request, root, cancel_file=None, directory=None):
    """Answer one request; the Java working files go beside the request (``directory``)."""
    from rdkit import Chem

    started = time.monotonic()
    root = Path(root)
    cfg = request["runtime"]
    deadline = started + cfg["timeout_seconds"]
    try:    # the Java runtime differs by platform, so it is pinned in the manifest but is not part of the request
        manifest = json.loads((root / MANIFEST).read_text(encoding="utf-8"))
        java, java_files = root / manifest["java"], manifest["java_sha256"]
    except (OSError, ValueError, KeyError, TypeError):
        raise WorkerError("The reference lookup files are missing. Reinstall Shift Happens.", "runtime_missing") from None

    def stop():
        if cancel_file and Path(cancel_file).exists():
            raise WorkerError("Reference lookup cancelled.", "cancelled")
        if time.monotonic() >= deadline:
            raise WorkerError("Reference lookup exceeded its time limit.", "timeout")

    stop()
    if request.get("kind") == "warm":
        return warm(root, cfg, java, java_files, stop, Path(directory or Path(cancel_file).parent))
    for path, expected in {**cfg["asset_sha256"], **java_files}.items():
        if (path, expected) not in _CHECKED:
            try:
                changed = digest(root / path) != expected
            except OSError:
                changed = True
            if changed:
                raise WorkerError("A reference lookup file has changed. Reinstall Shift Happens.", "checksum_mismatch")
            _CHECKED.add((path, expected))
        stop()
    mol, atom_ids, numbers, bonds = prepare_structure(request)
    directory = Path(directory or Path(cancel_file).parent)
    directory.mkdir(parents=True, exist_ok=True)
    mol_path = directory / "expanded.mol"
    Chem.MolToMolFile(mol, str(mol_path), forceV3000=False)
    solvent = SOLVENT_NAMES.get(request.get("solvent"), "Unreported")
    per_atom = [{"atom_id": atom_id, "provider_index": i, "atomic_number": n, "shift_ppm": None}
                for i, (atom_id, n) in enumerate(zip(atom_ids, numbers))]
    resonances = {"1H": [], "13C": []}
    missing = []
    timings = {}

    def lookup(number):
        before = time.monotonic()
        receipt = run_java(java, root / FOLDER, cfg, mol_path, number, solvent, cfg["stereo"], stop, directory)
        return receipt, time.monotonic() - before

    # Proton and carbon tables live in separate Java processes; ask both at once.
    print("Looking up 1H reference environments\nLooking up 13C reference environments", flush=True)
    with ThreadPoolExecutor(max_workers=2) as pool:
        answers = list(pool.map(lookup, (1, 6)))
    for (isotope, number), (receipt, timings[isotope]) in zip((("1H", 1), ("13C", 6)), answers):
        rows = validate_java_output(receipt, number, numbers, bonds)
        for row in rows:
            i = row["provider_index"]
            if not row["matched"]:
                missing.append({"atom_id": atom_ids[i], "provider_index": i, "nucleus": isotope,
                                "reason": "No matching local reference environment through six-to-one HOSE sphere fallback."})
                continue
            detail = {k: row.get(k) for k in ("sphere_depth", "sample_count", "stereo_used", "hose_code",
                        "reference_solvent", "stereo_requested", "stereo_lookup_available")}
            detail.update({"range_type": "observed-reference-range", "std_ppm": None})
            per_atom[i].update({"shift_ppm": row["mean_ppm"], "ppm_range": [row["min_ppm"], row["max_ppm"]],
                                "reference_details": detail})
            resonances[isotope].append({"atom_ids": [atom_ids[i]], "provider_indices": [i],
                "shift_ppm": row["mean_ppm"], "ppm_range": [row["min_ppm"], row["max_ppm"]], "weight": 1,
                "reference_details": detail, "representation": "resonance-centers"})
    stop()
    timings["total"] = time.monotonic() - started
    missing.sort(key=lambda item: item["provider_index"])
    limitations = ["Observed reference ranges are minima/maxima, not confidence intervals or presence probabilities.",
        "HOSE sphere depth measures how much local structure matched; low-depth matches can have broad ranges.",
        "The local jars expose reference-value counts but no standard deviation or individual reference IDs.",
        "Reference values can be pooled across solvents when no sufficiently detailed selected-solvent match exists.",
        "Chemical-shift centers only: couplings, multiplets, concentration and mixture composition are not predicted."]
    if missing:
        limitations.append("Some H/C environments have no local reference match and are omitted from expected sticks.")
    if any(v.get("reference_details", {}).get("stereo_lookup_available") is False for v in per_atom):
        limitations.append("Some upstream stereo-HOSE token streams were incompatible; those atoms use an explicitly reported 2D lookup.")
    return {"schema_version": 1, "status": "completed", "provider": PROVIDER,
        "identity_key": request["identity_key"], "representation": "resonance-centers", "couplings": None,
        "couplings_complete": False, "preview": True, "per_atom_shifts": per_atom, "resonances": resonances,
        "limitations": limitations, "missing_references": missing,
        "raw_response": {"identity_key": request["identity_key"],
            "input_molblock_sha256": hashlib.sha256(request["mol_block"].encode()).hexdigest(),
            "index_to_atom_id": atom_ids, "atomic_numbers": numbers,
            "reference": {"database_revision": cfg["database_revision"], "asset_sha256": cfg["asset_sha256"],
                          "solvent_requested": solvent, "stereo_requested": cfg["stereo"]},
            "timings_seconds": timings}}

