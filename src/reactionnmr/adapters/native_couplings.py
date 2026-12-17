"""Atom-checked local Mnova/Modgraph J predictions; no guessed coupling values."""
from __future__ import annotations

from contextlib import contextmanager
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import re
import subprocess
import time

from ..models import input_hash, new_id
from ..processing import normalize_solvent

ENGINE = "Modgraph NMRPredict Desktop"
METHOD = "mnova-modgraph-proton-couplings-v1"
SOLVENTS = {"chloroform": "Chloroform-d", "methanol": "Methanol-d4", "dimethylsulfoxide": "DMSO-d6",
           "acetone": "Acetone-d6", "acetonitrile": "Acetonitrile-d3", "benzene": "Benzene-d6",
           "water": "D2O", "tetrahydrofuran": "Tetrahydrofuran-d8", "toluene": "Toluene-d8",
           "dichloromethane": "Dichloromethane-d2"}
_TERM = re.compile(r"J\((\d+[a-z]?),\s*(\d+[a-z]?)\)=([+-]?(?:\d+(?:\.\d*)?|\.\d+))(sept|sext|quint|[dtq])")
_COUNT = {"d": 1, "t": 2, "q": 3, "quint": 4, "sext": 5, "sept": 6}


class CouplingError(RuntimeError):
    pass


class CouplingCancelled(CouplingError):
    pass


def runtime_status(settings=None):
    settings = settings or {}
    executable = Path(settings.get("mnova_executable") or
        Path(os.environ.get("PROGRAMFILES", "C:/Program Files")) / "Mestrelab Research S.L/MestReNova/MestReNova.exe")
    script = Path(__file__).resolve().parents[3] / "connectors/mnova/predict_couplings.qs"
    available = os.name == "nt" and executable.is_file() and script.is_file()
    return {"available": available, "executable": str(executable), "script": str(script),
            "reason": "Requires Windows Mnova with a working NMRPredict/Modgraph license."}


def prepare(molecule, solvent, settings=None):
    from rdkit import Chem
    from rdkit.Chem import rdDepictor
    normalized = normalize_solvent(solvent)
    if normalized not in SOLVENTS:
        raise CouplingError("Confirm a supported NMR solvent before generating couplings.")
    source = Chem.MolFromMolBlock(molecule.get("molblock", ""), removeHs=False)
    if source is None or any(a.HasQuery() for a in source.GetAtoms()):
        raise CouplingError("Coupling prediction requires a complete molecular structure.")
    ids = list(molecule.get("atom_ids", []))
    if len(ids) != source.GetNumAtoms() or len(set(ids)) != len(ids):
        raise CouplingError("The saved source atom map is invalid.")
    expanded = Chem.AddHs(source)
    for i in range(source.GetNumAtoms(), expanded.GetNumAtoms()):
        parent = expanded.GetAtomWithIdx(i).GetNeighbors()[0].GetIdx()
        ids.append(f"{ids[parent]}:generated-H-{i}")
    rdDepictor.Compute2DCoords(expanded)
    block = Chem.MolToMolBlock(expanded)
    runtime = runtime_status(settings)
    if not runtime["available"]:
        raise CouplingError(runtime["reason"])
    executable = Path(runtime["executable"])
    request = {"schema_version": 1, "method": METHOD, "engine": ENGINE,
               "identity_key": molecule["identity_key"], "source_mol_sha256": sha256(molecule["molblock"].encode()).hexdigest(),
               "molblock": block, "mol_sha256": sha256(block.encode()).hexdigest(),
               "atom_ids": ids, "solvent": SOLVENTS[normalized], "normalized_solvent": normalized,
               "runtime": runtime, "executable_size": executable.stat().st_size,
               "executable_mtime_ns": executable.stat().st_mtime_ns,
               "script_sha256": sha256(Path(runtime["script"]).read_bytes()).hexdigest()}
    # RDKit embeds a wall-clock timestamp in molfile headers. It is not chemistry.
    cache = dict(request, molblock="\n".join(block.splitlines()[3:]))
    cache.pop("mol_sha256")
    return request, input_hash(cache)


def _number(value):
    return isinstance(value, (float, int)) and not isinstance(value, bool) and math.isfinite(value)


def normalize_result(raw, request):
    """Verify native atom order and parse only explicit, source-associated J terms."""
    from rdkit import Chem
    if (not isinstance(raw, dict) or not raw.get("completed") or raw.get("error")
            or raw.get("request_id") != request["request_id"]
            or raw.get("mol_sha256") != request["mol_sha256"] or raw.get("engine") != ENGINE
            or normalize_solvent(raw.get("solvent")) != request["normalized_solvent"]
            or not str(raw.get("mnova_version", "")).startswith("17.")):
        raise CouplingError(str((raw.get("error") if isinstance(raw, dict) else None) or "The Mnova coupling receipt does not match this request/version."))
    expected = Chem.MolFromMolBlock(request["molblock"], removeHs=False)
    # Native Qt strings can contain CRLF; do not double-count carriage returns.
    observed = Chem.MolFromMolBlock(raw.get("native_molblock", "").replace("\r", ""), removeHs=False)
    def graph(mol):
        if mol is None:
            return None
        return ([ (a.GetAtomicNum(), a.GetIsotope(), a.GetFormalCharge()) for a in mol.GetAtoms()],
                sorted((min(b.GetBeginAtomIdx(), b.GetEndAtomIdx()), max(b.GetBeginAtomIdx(), b.GetEndAtomIdx()),
                        str(b.GetBondType())) for b in mol.GetBonds()),
                Chem.MolToSmiles(mol, isomericSmiles=True))
    if graph(expected) != graph(observed):
        raise CouplingError("Mnova changed the staged molecular graph or atom order; couplings were not attached.")
    results = raw.get("results")
    if not isinstance(results, list) or len(results) != 1 or results[0].get("sdfindex") != 0:
        raise CouplingError("Mnova did not return one molecular prediction.")
    if normalize_solvent(results[0].get("solvent")) != request["normalized_solvent"]:
        raise CouplingError("Mnova returned a different prediction solvent.")
    data = results[0].get("prediction", {}).get("metaData", {}).get("atoms", {})
    if not isinstance(data, dict) or not data:
        raise CouplingError("Mnova returned no proton coupling metadata. Check the local Modgraph license.")
    ids = request["atom_ids"]
    entries, tokens, warnings = {}, {}, []
    for key, value in data.items():
        index = value.get("atom", {}).get("index")
        if type(index) is not int or not 1 <= index <= len(ids) or str(index) != str(key):
            raise CouplingError("Invalid native coupling atom index.")
        atom = expected.GetAtomWithIdx(index-1)
        if atom.GetAtomicNum() != 1 or atom.GetDegree() != 1:
            raise CouplingError("Proton coupling row does not map to a hydrogen.")
        parent = atom.GetNeighbors()[0].GetIdx()+1
        text = str(value.get("J String", "")).strip()
        matches = list(_TERM.finditer(text))
        valid = text == "s" or bool(matches) and not _TERM.sub("", text).strip()
        token = matches[0][1] if matches else str(parent)
        if matches and (any(m[1] != token for m in matches) or int(re.match(r"\d+", token)[0]) != parent):
            valid = False
        try:
            native_shift = float(value.get("Shift"))
        except (TypeError, ValueError):
            native_shift = float("nan")
        if not math.isfinite(native_shift):
            valid = False
        entry = {"atom_id": ids[index-1], "provider_index": index-1, "parent": parent,
                 "native_shift_ppm": native_shift if math.isfinite(native_shift) else None,
                 "native_pattern": text, "token": token, "terms": matches, "valid": valid}
        entries[index-1] = entry
        tokens.setdefault(token, []).append(index-1)
    pairs, patterns = {}, {}
    for index, entry in entries.items():
        js, partners, problems = [], [], []
        if not entry["valid"]:
            problems.append("Native pattern could not be mapped unambiguously.")
        for term in entry["terms"] if entry["valid"] else []:
            target, value, count = term[2], float(term[3]), _COUNT[term[4]]
            targets = [other for other in tokens.get(target, []) if other != index]
            if len(targets) != count or not _number(value) or not 0 < abs(value) <= 1000:
                problems.append(f"Unresolved partner in {term[0]}.")
                continue
            for other in targets:
                if other == index:
                    problems.append("Native self-coupling rejected.")
                    continue
                pair = tuple(sorted((index, other)))
                previous = pairs.get(pair)
                if previous is not None and not math.isclose(previous, value, abs_tol=.02):
                    raise CouplingError("Conflicting reciprocal native coupling constants.")
                pairs[pair] = value
                # Chemically equivalent H atoms on one parent do not split each
                # other in this first-order display. Preserve their J in the table.
                equivalent = (entry["parent"] == entries[other]["parent"]
                              and abs(entry["native_shift_ppm"]-entries[other]["native_shift_ppm"]) < 1e-4)
                if not equivalent:
                    js.append(value)
                    partners.append(ids[other])
        if len(js) > 8:
            problems.append("More than eight partners; first-order display limit exceeded.")
        patterns[entry["atom_id"]] = {"couplings_hz": js, "partner_atom_ids": partners,
            "native_pattern": entry["native_pattern"], "native_shift_ppm": entry["native_shift_ppm"],
            "usable": not problems, "warnings": problems}
        warnings.extend(f"H{index+1}: {problem}" for problem in problems)
    missing = [ids[a.GetIdx()] for a in expected.GetAtoms() if a.GetAtomicNum() == 1 and a.GetIdx() not in entries]
    if missing:
        warnings.append(f"No native coupling pattern returned for {len(missing)} proton(s).")
    return {"method": METHOD, "engine": ENGINE, "mnova_version": raw["mnova_version"],
            "identity_key": request["identity_key"], "source_mol_sha256": request["source_mol_sha256"],
            "solvent": request["normalized_solvent"], "patterns": patterns,
            "couplings": [{"atom_pairs": [[ids[a], ids[b]]], "nuclei": [1, 1], "coupling_hz": j,
                           "uncertainty_hz": None, "source": ENGINE} for (a,b), j in sorted(pairs.items())],
            "coverage_complete": False, "missing_atom_ids": missing, "warnings": warnings,
            "limitations": ["Modgraph predicted J values; not measured couplings. No per-J uncertainty was provided.",
                            "First-order display omits strong-coupling and exchange effects; supplied native shifts are retained only as provenance."]}


@contextmanager
def _native_slot(cancelled):
    # Serialize vendor workers across projects and app processes in this session.
    import ctypes
    from ctypes import wintypes
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.CreateMutexW.argtypes = [ctypes.c_void_p, wintypes.BOOL, wintypes.LPCWSTR]
    kernel.CreateMutexW.restype = wintypes.HANDLE
    kernel.WaitForSingleObject.argtypes = [wintypes.HANDLE, wintypes.DWORD]
    kernel.ReleaseMutex.argtypes = [wintypes.HANDLE]
    kernel.CloseHandle.argtypes = [wintypes.HANDLE]
    handle = kernel.CreateMutexW(None, False, "Local\\ShiftHappens.MnovaCouplings")
    if not handle:
        raise CouplingError("Cannot acquire the native prediction worker lock.")
    acquired = False
    try:
        while not cancelled.is_set():
            result = kernel.WaitForSingleObject(handle, 100)
            if result in (0, 128):
                acquired = True
                break
            if result != 258:
                raise CouplingError("The native prediction worker lock failed.")
        if not acquired:
            raise CouplingCancelled("Coupling prediction cancelled.")
        yield
    finally:
        if acquired:
            kernel.ReleaseMutex(handle)
        kernel.CloseHandle(handle)


def run(request, directory, cancelled, progress=None, timeout=120):
    executable = Path(request["runtime"]["executable"])
    if (executable.stat().st_size != request["executable_size"]
            or executable.stat().st_mtime_ns != request["executable_mtime_ns"]
            or sha256(Path(request["runtime"]["script"]).read_bytes()).hexdigest() != request["script_sha256"]):
        raise CouplingError("The Mnova worker changed; request a fresh coupling prediction.")
    request = dict(request, request_id=new_id())
    directory = Path(directory) / request["request_id"]
    directory.mkdir(parents=True, exist_ok=False)
    if "," in str(directory):
        raise CouplingError("Mnova's script launcher cannot use a project path containing commas.")
    (directory / "structure.mol").write_text(request["molblock"], encoding="utf-8", newline="\n")
    (directory / "request.json").write_text(json.dumps(request), encoding="utf-8")
    if progress:
        progress("Waiting for the licensed Mnova coupling worker")
    with _native_slot(cancelled):
        if progress:
            progress("Mnova / Modgraph: predicting proton couplings in " + request["solvent"])
        startup = subprocess.STARTUPINFO()
        startup.dwFlags |= subprocess.STARTF_USESHOWWINDOW
        startup.wShowWindow = 0
        env = dict(os.environ)
        env.pop("QT_QPA_PLATFORM", None)
        process = subprocess.Popen([request["runtime"]["executable"], request["runtime"]["script"],
            "-sf", "shiftHappensCouplings,"+directory.resolve().as_posix()], startupinfo=startup, env=env)
        start, raw = time.monotonic(), None
        try:
            while time.monotonic()-start < timeout:
                if cancelled.wait(.1):
                    raise CouplingCancelled("Coupling prediction cancelled; no result published.")
                output = directory / "result.json"
                if output.exists():
                    try:
                        raw = json.loads(output.read_text(encoding="utf-8"))
                    except (OSError, ValueError):
                        continue
                    if raw.get("completed") or raw.get("error"):
                        normalized = normalize_result(raw, request)
                        return normalized, raw
                if process.poll() is not None:
                    break
            raise CouplingError("Mnova did not return couplings. Check NMRPredict licensing/VPN and retry; chemical shifts remain saved.")
        finally:
            # Only the fresh helper launched here is owned; never close a user's
            # existing Mnova session. Give successful scripts time to exit.
            if process.poll() is None:
                try:
                    process.wait(timeout=3 if raw and raw.get("completed") else .2)
                except subprocess.TimeoutExpired:
                    process.terminate()
                    process.wait(timeout=10)


def matching_prediction(store, candidate_id, solvent):
    """Only attach immutable results for this exact source graph and solvent."""
    candidate = store.get("candidate", candidate_id)
    molecule = store.get("molecule", candidate["molecule_id"])
    digest = sha256(molecule["molblock"].encode()).hexdigest()
    values = [p for p in store.list("coupling-prediction", candidate_id=candidate_id, status="completed")
              if p.get("molecule_id") == molecule["id"]
              and p.get("bundle", {}).get("identity_key") == molecule["identity_key"]
              and p["bundle"].get("source_mol_sha256") == digest
              and normalize_solvent(p["bundle"].get("solvent")) == normalize_solvent(solvent)]
    return values[-1] if values else None


def pattern_for_peak(peak, bundle):
    patterns = [bundle.get("patterns", {}).get(identifier) for identifier in peak.get("atom_ids", [])]
    if not patterns or any(not p or not p.get("usable") for p in patterns):
        return None
    # A grouped resonance is usable only when all contributing protons have the
    # same first-order pattern. Never concatenate partners across equivalent Hs.
    js = sorted(patterns[0]["couplings_hz"])
    if any(sorted(p["couplings_hz"]) != js for p in patterns):
        return None
    return patterns[0]
