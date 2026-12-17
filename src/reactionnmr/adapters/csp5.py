"""CSP5q prediction: the pinned model files, the worker handoff and the checked atom-linked receipt."""
from __future__ import annotations

import functools
import hashlib
import json
import math
from pathlib import Path
import threading

from .. import workers
from ..models import input_hash
from ..store import _io_path

PROVIDER = "CSP5"
VERSION = "0.2.19"
MANIFEST = "csp5.json"
SUPPORTED_ATOMIC_NUMBERS = frozenset({1, 6, 7, 8, 9, 14, 15, 16, 17, 35, 53})
MODEL_SHA256 = {"CSP5q-1H": "ddacc9b98ca71bd55820062f7f272c6ec1319ccfb35851de42f8878a31eed02c",
                "CSP5q-13C": "7664e6ddc1fb5848f14f842a41078df306f6e3b0972b80e134511e0c6033ee78"}
# Sample solvent, as processing.normalize_solvent names it -> the CSP5 proton model trained for it.
# Chloroform has none: the generic model is the chloroform-dominated one.
SOLVENT_MODELS = {
    "methanol": "CSP5-1H-cd3od", "dimethylsulfoxide": "CSP5-1H-dmso-d6", "water": "CSP5-1H-d2o",
    "benzene": "CSP5-1H-c6d6", "dichloromethane": "CSP5-1H-cd2cl2", "acetonitrile": "CSP5-1H-cd3cn",
    "acetone": "CSP5-1H-cd3cocd3", "tetrahydrofuran": "CSP5-1H-thf-d8", "dmfd7": "CSP5-1H-dmf-d7",
    "dmf": "CSP5-1H-dmf-d7", "pyridined5": "CSP5-1H-pyridine-d5", "pyridine": "CSP5-1H-pyridine-d5",
    "tfad": "CSP5-1H-cf3co2d", "tfa": "CSP5-1H-cf3co2d", "cf3co2d": "CSP5-1H-cf3co2d",
    "c2d2cl4": "CSP5-1H-c2d2cl4", "tced2": "CSP5-1H-c2d2cl4",
}
# The worker's printed stage lines and what the progress panel shows for them.
STAGES = {"Preparing checked ETKDG and MMFF/UFF geometries": "Preparing a checked 3D geometry",
          "Predicting CSP5q proton and carbon shifts with atom uncertainty": "Predicting proton and carbon shifts",
          "Predicting proton shifts with the solvent-specific CSP5 model": "Predicting proton shifts with the solvent's own model"}
MISSING = "The CSP5 model files are missing or have changed. Reinstall Shift Happens."
MANY = 200    # structures per worker request when many are predicted (matches workers.csp5.MOST_AT_ONCE)
_DIGESTS = {}    # (file, size, modification time) -> SHA-256, so an unchanged 18 MB model is hashed once per session
_DIGESTS_LOCK = threading.Lock()
_DIGESTS_LOADED = False
_MANY_CACHE_LOCK = threading.Lock()
_MANY_CACHE: dict[tuple[str, str, str], tuple[str, dict | str, str | None]] = {}
_MANY_CACHE_LIMIT = 8192


def _digests_file() -> Path:
    import tempfile
    return Path(tempfile.gettempdir()) / "sh-csp5-digests-v1.json"


def _load_digests_disk() -> None:
    global _DIGESTS_LOADED
    if _DIGESTS_LOADED:
        return
    _DIGESTS_LOADED = True
    try:
        raw = json.loads(_digests_file().read_text(encoding="utf-8"))
        if isinstance(raw, dict):
            for k, v in raw.items():
                parts = k.rsplit("|", 2)
                if len(parts) == 3 and isinstance(v, str):
                    _DIGESTS[(parts[0], int(parts[1]), int(parts[2]))] = v
    except Exception:
        pass


def _save_digests_disk() -> None:
    try:
        p = _digests_file()
        data = {f"{k[0]}|{k[1]}|{k[2]}": v for k, v in _DIGESTS.items()}
        tmp = p.with_name(f"{p.name}.{threading.get_ident()}.tmp")
        tmp.write_text(json.dumps(data), encoding="utf-8")
        tmp.replace(p)
    except Exception:
        pass


def _many_db_path() -> Path:
    import tempfile
    return Path(tempfile.gettempdir()) / "sh-csp5-many-v1.sqlite3"


@functools.lru_cache(maxsize=1)
def _build() -> tuple[str, str]:
    """The app's version and RDKit's. A stored answer, or a stored refusal, is of the build that made it: what the
    worker refuses changes with the app, and the conformers a shift is predicted from with RDKit."""
    import importlib.metadata
    from rdkit import rdBase
    try:
        app = importlib.metadata.version("reactionnmr-bridge")   # the distribution, as pyproject.toml names it
    except importlib.metadata.PackageNotFoundError:
        app = ""
    return app, rdBase.rdkitVersion


def _many_disk_key(config: dict, model: str | None, text: str) -> str:
    payload = json.dumps([
        _build(),
        VERSION,
        config.get("model_sha256", {}),
        config.get("solvent_model_sha256", {}),
        model or "",
        config.get("seed"),
        config.get("num_conformers"),
        config.get("max_iterations"),
        text,
    ], sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _many_disk_get(keys: list[str]) -> dict[str, tuple[str, dict | str, str | None]]:
    if not keys:
        return {}
    import sqlite3
    try:
        con = sqlite3.connect(str(_many_db_path()), timeout=5.0)
        try:
            con.execute("CREATE TABLE IF NOT EXISTS many_cache (k TEXT PRIMARY KEY, kind TEXT, val TEXT, model TEXT)")
            out = {}
            for i in range(0, len(keys), 500):
                chunk = keys[i:i + 500]
                q = ",".join("?" for _ in chunk)
                for k, kind, val_s, mod in con.execute(f"SELECT k, kind, val, model FROM many_cache WHERE k IN ({q})", chunk):
                    out[k] = (kind, json.loads(val_s), mod)
            return out
        finally:
            con.close()
    except Exception:
        return {}


def _many_disk_put(rows: list[tuple[str, str, dict | str, str | None]]) -> None:
    if not rows:
        return
    import sqlite3
    try:
        con = sqlite3.connect(str(_many_db_path()), timeout=5.0)
        try:
            con.execute("PRAGMA journal_mode=WAL")
            con.execute("CREATE TABLE IF NOT EXISTS many_cache (k TEXT PRIMARY KEY, kind TEXT, val TEXT, model TEXT)")
            con.executemany(
                "INSERT OR REPLACE INTO many_cache (k, kind, val, model) VALUES (?, ?, ?, ?)",
                [(k, kind, json.dumps(val, allow_nan=False), mod) for k, kind, val, mod in rows],
            )
            con.commit()
        finally:
            con.close()
    except Exception:
        pass


def solvent_model(solvent, config):
    """The installed solvent-specific proton model for this sample solvent, or None."""
    from ..processing import normalize_solvent
    model = SOLVENT_MODELS.get(normalize_solvent(solvent))
    return model if model in config.get("solvent_model_sha256", {}) else None


class CSP5Error(RuntimeError):
    pass


class CSP5Cancelled(CSP5Error):
    pass


def model_file(model):
    return f"csp5/models/{model}/best_model.pt"


def _validated_config(config):
    """The manifest setup writes beside the model files: every file by its path under the root, with its hash."""
    try:
        result = json.loads(json.dumps(config, allow_nan=False))
        if result.get("schema_version") != 2 or result.get("csp5_version") != VERSION or result.get("device") != "cpu":
            raise ValueError
        assets = result.get("asset_sha256")
        if (not isinstance(assets, dict) or not assets or len(assets) > 300 or result.get("model_sha256") != MODEL_SHA256
                or not all(isinstance(name, str) and name.startswith("csp5/") and ".." not in name.split("/")
                           and "\\" not in name and workers.is_digest(digest) for name, digest in assets.items())):
            raise ValueError
        solvent_models = result.setdefault("solvent_model_sha256", {})
        if not isinstance(solvent_models, dict) or not set(solvent_models) <= set(SOLVENT_MODELS.values()):
            raise ValueError
        for model, expected in {**MODEL_SHA256, **solvent_models}.items():
            if assets.get(model_file(model)) != expected:
                raise ValueError
        for name, default, low, high, integer in (
            ("threads", 4, 1, 32, True), ("seed", 2026, 0, 2147483647, True),
            ("num_conformers", 1, 1, 16, True), ("max_iterations", 1000, 100, 5000, True),
            ("temperature_k", 298.15, 100, 500, False), ("timeout_seconds", 300, 1, 3600, False)):
            result[name] = workers.setting(result, name, default, low, high, integer)
        return result
    except (TypeError, ValueError, AttributeError, workers.WorkerError):
        raise CSP5Error(MISSING) from None


def csp5_runtime_status(settings=None):
    try:
        adapter = LocalCSP5Adapter()
        if not all(_io_path(adapter.root / name).is_file() for name in adapter.config["asset_sha256"]):
            raise CSP5Error(MISSING)
        return {"available": True, "provider": PROVIDER, "model": "CSP5q-1H / CSP5q-13C", "config": adapter.config,
                "reason": "CSP5 proton and carbon models with "
                          f"{len(adapter.config['solvent_model_sha256'])} solvent-specific proton models are installed."}
    except CSP5Error as error:
        return {"available": False, "reason": str(error), "provider": PROVIDER}


runtime_status = csp5_runtime_status


def prepare_request(molecule, solvent, config):
    from rdkit import Chem
    from .structures import normalize_structure
    text = molecule.get("molblock", molecule.get("mol_block"))
    if not isinstance(text, str) or len(text) > 1_000_000:
        raise CSP5Error("A complete saved MOL block is required.")
    mol = Chem.MolFromMolBlock(text, removeHs=False, strictParsing=True)
    if mol is None or not mol.GetNumAtoms():
        raise CSP5Error("The saved molecule cannot be restored.")
    unsupported = sorted({atom.GetSymbol() for atom in mol.GetAtoms() if atom.GetAtomicNum() not in SUPPORTED_ATOMIC_NUMBERS})
    if unsupported:
        raise CSP5Error("CSP5 has no trained element token for: " + ", ".join(unsupported))
    if len(Chem.GetMolFrags(mol)) != 1:
        raise CSP5Error("CSP5 predicts one connected species at a time; draw an ion without its counter-ion.")
    if any(a.HasQuery() or a.GetNumRadicalElectrons() or a.GetIsotope() for a in mol.GetAtoms()):
        raise CSP5Error("Resolve query atoms, radicals and isotope labels before CSP5 prediction.")
    if mol.GetStereoGroups() or (workers.open_stereo(mol) and workers.one_enantiomer(mol) is None):
        raise CSP5Error("Specify stereochemistry before CSP5 geometry prediction.")
    normalized = normalize_structure(text, format="mol")
    if normalized.identity_key != molecule.get("identity_key"):
        raise CSP5Error("Saved molecular identity differs from the supplied MOL block.")
    source_count = mol.GetNumAtoms()
    ids = molecule.get("atom_ids", list(normalized.atom_ids))
    if (not isinstance(ids, list) or len(ids) != source_count
            or any(not isinstance(value, str) or not value or len(value) > 300 for value in ids)
            or len(set(ids)) != source_count):
        raise CSP5Error("Saved atom IDs must be unique and match MOL atom order.")
    expanded = Chem.AddHs(mol)
    if expanded.GetNumAtoms() > 160:
        raise CSP5Error("CSP5 preview supports at most 160 atoms including hydrogens.")
    all_ids, source_indices, generated = list(ids), list(range(source_count)), []
    for index in range(source_count, expanded.GetNumAtoms()):
        parent = expanded.GetAtomWithIdx(index).GetNeighbors()[0].GetIdx()
        all_ids.append(f"{ids[parent]}:generated-H-{index}")
        source_indices.append(parent)
        generated.append(index)
    if len(set(all_ids)) != len(all_ids):
        raise CSP5Error("Generated hydrogen IDs collide with saved IDs.")
    if not isinstance(solvent, str) or not solvent or len(solvent) > 200:
        raise CSP5Error("Record the sample solvent before prediction.")
    model = solvent_model(solvent, config)
    return {"schema_version": 1, "mol_block": text, "atom_ids": ids,
            "identity_key": normalized.identity_key, "solvent": solvent, "runtime": config,
            **({"solvent_model": model} if model else {})}, {
                "atom_ids": all_ids, "atomic_numbers": [a.GetAtomicNum() for a in expanded.GetAtoms()],
                "source_atom_indices": source_indices, "generated_hydrogen_indices": generated}


class LocalCSP5Adapter:
    """``root`` is the folder holding ``csp5.json`` and the files it lists; the installed one unless given."""

    def __init__(self, config=None, root=None):
        self._custom_root = root is not None
        try:
            self.root = Path(root) if root else workers.runtime_root()
            self.config = _validated_config(config if config is not None else workers.manifest(_io_path(self.root / MANIFEST)))
        except workers.WorkerError:
            raise CSP5Error(MISSING) from None

    def prepare(self, molecule, solvent):
        request, expected = prepare_request(molecule, solvent, self.config)
        return request, expected, input_hash({"workflow": "local-csp5q-worker-v2", "request": request})

    def validate_assets(self, cancelled):
        with _DIGESTS_LOCK:
            _load_digests_disk()
        dirty = False
        for name, expected in self.config["asset_sha256"].items():
            if cancelled.is_set():
                raise CSP5Cancelled("CSP5 prediction cancelled.")
            path = _io_path(self.root / name)
            try:
                state = path.stat()
                key = (str(path), state.st_size, state.st_mtime_ns)
                digest = _DIGESTS.get(key)
                if digest is None:
                    digest = workers.digest_file(path, cancelled)
                    with _DIGESTS_LOCK:
                        _DIGESTS[key] = digest
                    dirty = True
            except workers.WorkerCancelled:
                raise CSP5Cancelled("CSP5 prediction cancelled.") from None
            except (OSError, workers.WorkerError):
                raise CSP5Error(MISSING) from None
            if digest != expected:
                raise CSP5Error(MISSING)
        if dirty:
            with _DIGESTS_LOCK:
                _save_digests_disk()

    def run(self, request, expected, directory, cancelled, progress=None):
        if request.get("runtime") != self.config:
            raise CSP5Error("This saved request was made with other CSP5 model files; predict the compound again.")
        self.validate_assets(cancelled)
        try:
            result = workers.run("csp5", self.root, request, _io_path(Path(directory)), cancelled,
                                 self.config["timeout_seconds"], STAGES, progress)
        except workers.WorkerCancelled:
            raise CSP5Cancelled("CSP5 prediction cancelled; no result was saved.") from None
        except workers.WorkerError as error:
            raise CSP5Error(f"{error} ({error.code})") from None
        self.validate_result(result, request, expected)
        return result

    def warm(self, solvent, cancelled):
        """Start the worker and load its models (``workers.csp5.warm``) before the first compound asks for them."""
        import tempfile
        self.validate_assets(cancelled)
        model = solvent_model(solvent, self.config) if solvent else None
        with tempfile.TemporaryDirectory(prefix="shift-happens-warm-") as folder:
            workers.run("csp5", self.root, {"schema_version": 1, "kind": "warm", "runtime": self.config, **({"solvent_model": model} if model else {})},
                        _io_path(Path(folder) / "warm"), cancelled, self.config["timeout_seconds"])

    def predict_many(self, smiles, solvent, cancelled, progress=None, fresh=False):
        """Shift centres for many structures at once, for choosing among them (``workers.csp5.predict_many``).

        Returns ``{"predicted": {smiles: {"molecule", "source"}}, "failed": {smiles: reason}, "model": name}``. A
        ``molecule`` and its ``source`` are what `multispectral.hc_signals` takes; a shift carries the model's
        uncertainty where the model states one. Nothing is saved: these are not the checked, quantile-bearing
        predictions a compound on the list gets, and a report never cites them.
        ``progress`` is called with a sentence after each batch. ``fresh``: every structure is asked of the worker,
        none answered from what an earlier request left in memory or on disk (the start-up check tests the worker).
        """
        import tempfile

        from .structures import unlabeled_smiles

        self.validate_assets(cancelled)
        model = solvent_model(solvent, self.config) if solvent else None
        asked = {text: unlabeled_smiles(text) for text in smiles}   # an isotope label is no input of the model
        wanted_all = list(dict.fromkeys(asked.values()))
        predicted, failed, ran = {}, {}, None
        cache_prefix = (str(self.root), model or "")
        wanted = []
        with _MANY_CACHE_LOCK:
            for text in wanted_all:
                hit = None if fresh else _MANY_CACHE.get((*cache_prefix, text))
                if hit is not None:
                    kind, val, hit_model = hit
                    if kind == "ok":
                        predicted[text] = val
                    else:
                        failed[text] = val
                    ran = ran or hit_model
                else:
                    wanted.append(text)
        use_disk = (not self._custom_root) and ("PYTEST_CURRENT_TEST" not in __import__("os").environ)
        if wanted and use_disk and not fresh:
            dkeys = {text: _many_disk_key(self.config, model, text) for text in wanted}
            disk_hits = _many_disk_get(list(dkeys.values()))
            still_wanted = []
            for text in wanted:
                hit = disk_hits.get(dkeys[text])
                if hit is not None:
                    kind, val, hit_model = hit
                    if kind == "ok":
                        predicted[text] = val
                    else:
                        failed[text] = val
                    ran = ran or hit_model
                    with _MANY_CACHE_LOCK:
                        _MANY_CACHE[(*cache_prefix, text)] = hit
                else:
                    still_wanted.append(text)
            wanted = still_wanted
        if wanted:
            with tempfile.TemporaryDirectory(prefix="shift-happens-many-") as folder:
                for start in range(0, len(wanted), MANY):
                    batch = wanted[start:start + MANY]
                    request = {"schema_version": 1, "kind": "many", "smiles": batch, "runtime": self.config,
                               **({"solvent_model": model} if model else {})}
                    try:
                        result = workers.run("csp5", self.root, request, _io_path(Path(folder) / str(start)), cancelled,
                                             self.config["timeout_seconds"])
                    except workers.WorkerCancelled:
                        raise CSP5Cancelled("CSP5 prediction cancelled.") from None
                    except workers.WorkerError as error:
                        raise CSP5Error(f"{error} ({error.code})") from None
                    answered, refused = result.get("predicted"), result.get("failed")
                    if (result.get("provider") != PROVIDER or result.get("kind") != "many" or not isinstance(answered, dict)
                            or not isinstance(refused, dict) or set(answered) | set(refused) != set(batch) or set(answered) & set(refused)):
                        raise CSP5Error("CSP5 answered for other structures than the ones asked for.")
                    ran = result.get("model") or ran
                    failed.update({text: str(reason)[:300] for text, reason in refused.items()})
                    for text, entry in answered.items():
                        try:   # one answer that fails its checks drops that structure alone, with the reason
                            predicted[text] = self._many_entry(text, entry)
                        except CSP5Error as error:
                            failed[text] = str(error)
                    disk_rows = []
                    with _MANY_CACHE_LOCK:
                        if len(_MANY_CACHE) + len(batch) > _MANY_CACHE_LIMIT:
                            _MANY_CACHE.clear()
                        for text in batch:
                            if text in predicted:
                                _MANY_CACHE[(*cache_prefix, text)] = ("ok", predicted[text], ran)
                                if use_disk:
                                    disk_rows.append((_many_disk_key(self.config, model, text), "ok", predicted[text], ran))
                            elif text in failed:
                                _MANY_CACHE[(*cache_prefix, text)] = ("fail", failed[text], ran)
                                if use_disk:
                                    disk_rows.append((_many_disk_key(self.config, model, text), "fail", failed[text], ran))
                    if disk_rows:
                        _many_disk_put(disk_rows)
                    if progress:
                        progress(f"{min(len(wanted_all) - len(wanted) + start + MANY, len(wanted_all))} of {len(wanted_all)} structures predicted")
        from .structures import strip_deuterium_1h
        labeled = {text: plain for text, plain in asked.items() if text != plain}   # answered under the labeled SMILES
        predicted.update({text: strip_deuterium_1h(text, {"molecule": dict(predicted[plain]["molecule"], id=text),
                                                          "source": dict(predicted[plain]["source"], id="csp5-many:" + text, molecule_id=text)})
                          for text, plain in labeled.items() if plain in predicted})
        failed.update({text: failed[plain] for text, plain in labeled.items() if plain in failed})
        return {"predicted": {text: predicted[text] for text in asked if text in predicted},
                "failed": {text: failed[text] for text in asked if text in failed}, "model": ran}

    @staticmethod
    def _many_entry(text, entry):
        """One answer of a request for many, as a molecule record and a prediction source, after its checks."""
        from rdkit import Chem
        try:
            mol = Chem.MolFromMolBlock(entry["molblock"], removeHs=False)
            ids, resonances = entry["atom_ids"], entry["resonances"]
            numbers = dict(zip(ids, (atom.GetAtomicNum() for atom in mol.GetAtoms())))
            good = (len(ids) == mol.GetNumAtoms() == len(set(ids)) and set(resonances) == {"1H", "13C"}
                    and Chem.MolToSmiles(Chem.RemoveHs(mol)) == Chem.MolToSmiles(Chem.MolFromSmiles(workers.submitted_smiles(text)))
                    and all(isinstance(row["shift_ppm"], (int, float)) and math.isfinite(row["shift_ppm"])
                            and len(row["atom_ids"]) == 1 and numbers[row["atom_ids"][0]] == number
                            for isotope, number in (("1H", 1), ("13C", 6)) for row in resonances[isotope]))
        except (KeyError, TypeError, AttributeError):
            good = False
        if not good:
            raise CSP5Error("CSP5 returned shifts that do not belong to the structure asked for.")
        return {"molecule": {"id": text, "molblock": entry["molblock"], "atom_ids": ids},
                "source": {"id": "csp5-many:" + text, "molecule_id": text,
                           "bundle": {"resonances": {isotope: [
                               {"shift_ppm": float(row["shift_ppm"]), "atom_ids": list(row["atom_ids"]),
                                **({"uncertainty_ppm": float(row["uncertainty_ppm"])}
                                   if isinstance(row.get("uncertainty_ppm"), (int, float)) and math.isfinite(row["uncertainty_ppm"]) else {})}
                               for row in rows] for isotope, rows in resonances.items()}}}}

    def validate_result(self, result, request, expected):
        def require(condition):
            if not condition:
                raise CSP5Error("CSP5 receipt failed identity, atom mapping, uncertainty or pinned provenance validation.")

        def finite(value):
            return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)

        require(isinstance(result, dict) and result.get("schema_version") == 1 and result.get("provider") == PROVIDER
                and result.get("status") == "completed" and result.get("identity_key") == request["identity_key"])
        require(result.get("representation") == "resonance-centers" and result.get("couplings") is None
                and result.get("couplings_complete") is False and result.get("preview") is True)
        raw = result.get("raw_response", {})
        require(isinstance(raw, dict) and raw.get("identity_key") == request["identity_key"]
                and raw.get("input_molblock_sha256") == hashlib.sha256(request["mol_block"].encode()).hexdigest()
                and raw.get("index_to_atom_id") == expected["atom_ids"] and raw.get("atomic_numbers") == expected["atomic_numbers"]
                and raw.get("source_atom_indices") == expected["source_atom_indices"]
                and raw.get("generated_hydrogen_indices") == expected["generated_hydrogen_indices"])
        require(result.get("atom_mapping") == {str(i): [source] for i, source in enumerate(expected["source_atom_indices"])})
        values = result.get("per_atom_shifts")
        require(isinstance(values, list) and len(values) == len(expected["atom_ids"]))
        centers = {"1H": [], "13C": []}
        for index, (atom_id, number) in enumerate(zip(expected["atom_ids"], expected["atomic_numbers"])):
            item = values[index]
            source = expected["source_atom_indices"][index]
            generated = index in expected["generated_hydrogen_indices"]
            require(isinstance(item, dict) and item.get("provider_index") == index and item.get("atom_id") == atom_id
                    and item.get("atomic_number") == number and item.get("source_atom_indices") == [source]
                    and item.get("generated_hydrogen") is generated)
            if number not in (1, 6):
                require(item.get("shift_ppm") is None)
                continue
            shift, deviation, lower, upper = (item.get(name) for name in ("shift_ppm", "uncertainty_ppm", "shift_q05_ppm", "shift_q95_ppm"))
            require(all(finite(value) for value in (shift, deviation, lower, upper)) and deviation >= 0 and lower <= shift <= upper)
            centers["1H" if number == 1 else "13C"].append(item)
        resonances = result.get("resonances")
        require(isinstance(resonances, dict) and set(resonances) == {"1H", "13C"})
        for isotope, atoms in centers.items():
            rows = resonances[isotope]
            require(isinstance(rows, list) and len(rows) == len(atoms))
            for row, atom in zip(rows, atoms):
                index = atom["provider_index"]
                require(isinstance(row, dict) and row.get("atom_ids") == [atom["atom_id"]]
                        and row.get("provider_indices") == [index] and row.get("atom_indices") == [index]
                        and row.get("source_atom_indices") == atom["source_atom_indices"]
                        and row.get("generated_hydrogen_indices") == ([index] if atom["generated_hydrogen"] else [])
                        and row.get("representation") == "resonance-centers")
                require(all(row.get(name) == atom[name] for name in ("shift_ppm", "uncertainty_ppm", "shift_q05_ppm", "shift_q95_ppm")))
        provenance = raw.get("csp5", {})
        require(isinstance(provenance, dict) and provenance.get("version") == VERSION
                and provenance.get("asset_sha256") == self.config["asset_sha256"]
                and provenance.get("model_sha256") == self.config["model_sha256"]
                and provenance.get("sample_solvent") == request["solvent"])
        # Proton centres come from a solvent-specific model exactly when the request asked for one.
        requested = request.get("solvent_model")
        receipt = provenance.get("solvent_model")
        require(provenance.get("solvent_specific") is bool(requested) and (receipt is None) is (requested is None))
        if requested:
            require(isinstance(receipt, dict) and receipt.get("model_name") == requested
                    and receipt.get("model_id") == requested.lower() and receipt.get("device") in ("cpu", "cuda")
                    and requested in self.config["solvent_model_sha256"])
        models = provenance.get("models", {})
        require(isinstance(models, dict) and set(models) == {isotope for isotope, rows in centers.items() if rows})
        for isotope, model in models.items():
            require(isinstance(model, dict) and model.get("model_name") == "CSP5q-"+isotope
                    and model.get("model_id") == ("CSP5q-"+isotope).lower() and model.get("device") in ("cpu", "cuda"))
        geometry = raw.get("optimized_geometry_angstrom")
        require(isinstance(geometry, list) and len(geometry) == len(values)
                and all(isinstance(row, list) and len(row) == 3 and all(finite(value) for value in row) for row in geometry))
        check = raw.get("geometry_validation", {})
        require(isinstance(check, dict) and check.get("identity_key") == request["identity_key"]
                and check.get("connectivity_preserved") is True and check.get("stereochemistry_preserved") is True)
        optimization = raw.get("optimization", {})
        require(isinstance(optimization, dict) and optimization.get("backend") in ("MMFF94", "UFF")
                and optimization.get("converged") is True and optimization.get("seed") == self.config["seed"]
                and optimization.get("temperature_k") == self.config["temperature_k"])
        count, weights = optimization.get("conformer_count"), result.get("boltzmann_weights")
        require(type(count) is int and 1 <= count <= self.config["num_conformers"]
                and isinstance(weights, list) and len(weights) == count
                and all(finite(value) and 0 <= value <= 1 for value in weights) and abs(sum(weights)-1) < 1e-8)
        per_conformer = result.get("per_conformer_shifts")
        if per_conformer is not None:
            require(isinstance(per_conformer, list) and len(per_conformer) == count
                    and all(isinstance(row, list) and len(row) == len(values) for row in per_conformer))
            for index, number in enumerate(expected["atomic_numbers"]):
                require(all(finite(row[index]) if number in (1, 6) else row[index] is None for row in per_conformer))
                if number in (1, 6):
                    require(abs(sum(weight*row[index] for weight, row in zip(weights, per_conformer)) - values[index]["shift_ppm"]) < 1e-8)
        timings = raw.get("timings_seconds", {})
        require(isinstance(timings, dict) and set(timings) >= {"geometry_and_initialization", "inference", "total"}
                and all(finite(value) and value >= 0 for value in timings.values()))
        require(isinstance(result.get("limitations"), list) and bool(result["limitations"]))


CHECK_SMILES = "CCO"    # ethanol: the start-up check's one small prediction


def self_check() -> str | None:
    """None when CSP5 predicts one small molecule in chloroform the way an analysis does (``predict_many``); otherwise
    one sentence saying why not. The worker is asked each time, whatever answer an earlier start stored. A worker it
    started is let go again (``workers.stop_idle``); one that ran already, for another window or a batch, is left as
    it is."""
    import threading
    try:
        answer = LocalCSP5Adapter().predict_many([CHECK_SMILES], "CDCl3", threading.Event(), fresh=True)
    except CSP5Error as error:
        text = str(error)
        if text == MISSING:
            return "The prediction model files are missing or damaged."
        if "(runtime_missing)" in text:
            return "The prediction program could not start."
        if "(timeout)" in text:
            return "The prediction program took too long to answer a test molecule."
        return "The prediction program stopped before it answered a test molecule."
    except Exception as error:      # anything else is as fatal for the analysis; the type is the reason known
        return f"A test prediction failed ({type(error).__name__})."
    finally:
        workers.stop_idle("csp5")
    if CHECK_SMILES not in answer["predicted"]:
        return "The prediction program gave no shifts for a test molecule."
    return None


CSP5Adapter = LocalCSP5Adapter
