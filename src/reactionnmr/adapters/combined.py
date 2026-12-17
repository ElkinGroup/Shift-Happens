"""Choose a local predictor by chemistry and retain an independent HOSE check.

Model uncertainty, empirical reference ranges and mixture presence are distinct. No probability of presence is
produced here. A structure drawn without the stereochemistry the model needs (an unmarked double bond, open
stereocentres) is predicted as each of its stereoisomers (at most ``MOST_ISOMERS``), and each shift is the envelope of
theirs: its centre, with the uncertainty widened by half their spread (``stereo_envelope``).
"""
from __future__ import annotations

from copy import deepcopy
import importlib
import math
from pathlib import Path

from ..models import input_hash

PROVIDER = "Combined local"
WORKFLOW = "combined-local-v1"
SPECS = {
    "CSP5": ("csp5", "LocalCSP5Adapter", "csp5_runtime_status"),
    "NMRNet": ("nmrnet", "NMRNetAdapter", "nmrnet_runtime_status"),
    "nmrshiftdb2": ("shiftdb", "ShiftdbAdapter", "shiftdb_runtime_status"),
}


MOST_ISOMERS = 4   # stereoisomers predicted for a structure whose stereo is not drawn (mirror images count once)
OPEN_STEREO = "Specify stereochemistry"   # how CSP5 and NMRNet refuse a structure whose stereo is not drawn


class CombinedPredictionError(RuntimeError):
    pass


class CombinedPredictionCancelled(CombinedPredictionError):
    pass


def _module(provider):
    return importlib.import_module(f".{SPECS[provider][0]}", __package__)


def preferred_provider(molecule):
    """Select a route from the complete structure, including all heteroatoms."""
    from rdkit import Chem
    mol = Chem.MolFromMolBlock(molecule.get("molblock", ""), removeHs=False, strictParsing=True)
    if mol is None or not mol.GetNumAtoms():
        raise CombinedPredictionError("A complete saved molecular structure is required.")
    if any(a.HasQuery() or a.GetAtomicNum() == 0 for a in mol.GetAtoms()):
        raise CombinedPredictionError("Resolve query atoms and abbreviations before prediction.")
    return "NMRNet" if any(a.GetAtomicNum() == 5 for a in mol.GetAtoms()) else "CSP5"


def combined_runtime_status(settings=None):
    settings = settings or {}
    models = {}
    for name, (_, _, status_name) in SPECS.items():
        try:
            models[name] = getattr(_module(name), status_name)(settings)
        except (ImportError, AttributeError):
            models[name] = {"available": False, "reason": f"{name} integration is unavailable."}
    ready = [name for name, state in models.items() if state.get("available")]
    return {"available": bool(ready), "models": models,
            "reason": ("Available locally: " + ", ".join(ready)) if ready else
                      "The prediction files were not found. Reinstall Shift Happens."}


def warm(solvent=None, cancelled=None, providers=("CSP5", "nmrshiftdb2")):
    """Start CSP5's and nmrshiftdb2's workers and load their models on threads of their own, and return at once: an
    analysis's first compound then does not wait for them (on a crude, 11 s for CSP5 and then 4.5 s for nmrshiftdb2 of
    the 20 s its eleven compounds took, one after the other). A predictor that cannot start is left to the first request,
    which says why; a request made meanwhile waits for the warm-up, which holds the worker (``workers.run``)."""
    import threading
    from .. import machine
    cancelled = cancelled or threading.Event()
    if machine.predictors_by_turns():   # the others are loaded when their turn comes (``workers.run``)
        providers = providers[:1]

    def one(provider):
        try:
            module = _module(provider)
            getattr(module, SPECS[provider][1])().warm(solvent, cancelled)
        except Exception:   # the first real request starts it and reports what is wrong
            pass

    for provider in providers:
        threading.Thread(target=one, args=(provider,), name=f"warm {provider}", daemon=True).start()


def reference_agreement(primary, reference):
    """Compare mapped atoms, never treating broad ranges as calibrated confidence."""
    output = {}
    for nucleus, rows in primary.get("resonances", {}).items():
        reference_rows = reference.get("resonances", {}).get(nucleus, [])
        by_atoms = {tuple(row.get("atom_ids", [])): row for row in reference_rows if row.get("atom_ids")}
        compared = []
        for row in rows:
            ids = row.get("atom_ids", [])
            match = by_atoms.get(tuple(ids))
            value = row.get("shift_ppm")
            if not match or not isinstance(value, (int, float)) or not math.isfinite(value):
                continue
            bounds = match.get("ppm_range") or match.get("reference_range_ppm")
            detail = match.get("reference_details", {})
            if bounds is None and isinstance(detail, dict):
                bounds = detail.get("range_ppm")
            center = match.get("shift_ppm")
            valid_bounds = (isinstance(bounds, (list, tuple)) and len(bounds) == 2
                            and all(isinstance(v, (int, float)) and not isinstance(v, bool)
                                    and math.isfinite(v) for v in bounds))
            item = {"atom_ids": list(ids), "provider_indices": row.get("provider_indices", []),
                    "model_shift_ppm": value, "reference_shift_ppm": center,
                    "reference_details": deepcopy(detail)}
            if valid_bounds:
                low, high = sorted(bounds)
                item.update(reference_range_ppm=[low, high], inside_reference_range=low <= value <= high)
            if isinstance(center, (int, float)) and math.isfinite(center):
                item["difference_ppm"] = value - center
            compared.append(item)
        output[nucleus] = compared
    return output


def stereoisomers(molecule) -> list:
    """``[(smiles, molecule record)]``: the stereoisomers of a structure drawn without the stereo a model needs, its
    open elements decided and the rest kept, mirror images once, at most ``MOST_ISOMERS``, in canonical order so the
    request repeats. Atom order and atom ids are kept, so the isomers' shifts line up atom by atom."""
    from rdkit import Chem
    from rdkit.Chem import rdDepictor
    from rdkit.Chem.EnumerateStereoisomers import EnumerateStereoisomers, StereoEnumerationOptions
    from .structures import normalize_structure

    mol = Chem.MolFromMolBlock(molecule.get("molblock", ""), removeHs=False, strictParsing=True)
    if mol is None:
        return []

    def mirror(isomer):
        image = Chem.Mol(isomer)
        for atom in image.GetAtoms():
            tag = atom.GetChiralTag()
            atom.SetChiralTag({Chem.ChiralType.CHI_TETRAHEDRAL_CW: Chem.ChiralType.CHI_TETRAHEDRAL_CCW,
                               Chem.ChiralType.CHI_TETRAHEDRAL_CCW: Chem.ChiralType.CHI_TETRAHEDRAL_CW}.get(tag, tag))
        return Chem.MolToSmiles(Chem.RemoveHs(image))

    found = {}
    options = StereoEnumerationOptions(onlyUnassigned=True, unique=True, maxIsomers=64)
    for isomer in EnumerateStereoisomers(mol, options=options):
        Chem.AssignStereochemistry(isomer, cleanIt=True, force=True)
        smiles = Chem.MolToSmiles(Chem.RemoveHs(isomer))
        if smiles not in found and mirror(isomer) not in found:
            found[smiles] = isomer
    records = []
    for smiles in sorted(found):
        isomer = Chem.Mol(found[smiles])
        rdDepictor.Compute2DCoords(isomer)   # a molblock carries a double bond's geometry in its coordinates
        Chem.WedgeMolBonds(isomer, isomer.GetConformer())
        block = Chem.MolToMolBlock(isomer)
        back = Chem.MolFromMolBlock(block, removeHs=False)
        if back is None or Chem.MolToSmiles(Chem.RemoveHs(back)) != smiles:
            continue   # this isomer does not survive the round trip: it is not asked for
        records.append((smiles, dict(molecule, molblock=block, identity_key=normalize_structure(block, format="mol").identity_key)))
        if len(records) == MOST_ISOMERS:
            break
    return records


def stereo_envelope(results, smiles, identity_key) -> dict:
    """One prediction from those of a structure's stereoisomers: each atom's shift is the centre of the isomers'
    shifts, its uncertainty the largest of theirs widened by half their spread, so a peak that fits any isomer fits
    the envelope (E and Z can differ by more than a mean hides). ``isomer_shifts`` keeps each
    isomer's value, ``stereo_envelope`` the isomers and their full results (each checked against its own request)."""
    bundle = deepcopy(results[0])
    for isotope, rows in bundle.get("resonances", {}).items():
        others = [{tuple(row["atom_ids"]): row for row in result.get("resonances", {}).get(isotope, [])} for result in results]
        for row in rows:
            alike = [table.get(tuple(row["atom_ids"])) for table in others]
            if any(item is None for item in alike):
                continue
            shifts = [float(item["shift_ppm"]) for item in alike]
            low, high = min(shifts), max(shifts)
            row["isomer_shifts"] = shifts
            row["shift_ppm"] = round((low + high) / 2, 4)
            own = max(float(item.get("uncertainty_ppm") or 0.) for item in alike)
            row["uncertainty_ppm"] = round(own + (high - low) / 2, 4)
            for key, pick in (("shift_q05_ppm", min), ("shift_q95_ppm", max)):
                if all(isinstance(item.get(key), (int, float)) for item in alike):
                    row[key] = pick(float(item[key]) for item in alike)
    for key in ("per_atom_shifts", "per_conformer_shifts", "boltzmann_weights", "raw_response"):
        bundle.pop(key, None)   # one isomer's: they would not describe the envelope
    bundle["identity_key"] = identity_key
    bundle["stereo_envelope"] = {"isomers": list(smiles), "results": results}
    bundle.setdefault("limitations", []).append(
        f"Its stereochemistry is not drawn: predicted as {len(results)} stereoisomer{'s' if len(results) != 1 else ''}, "
        "each shift the envelope of theirs.")
    return bundle


def main_model_failed(bundle, request) -> bool:
    """Whether a prediction holds the reference values only because the model that takes the structure failed while it
    ran (its time limit, a worker that stopped). It serves until the compound is asked for again, and the model is
    then run again; the reference values of a structure the model refuses are its answer and are kept."""
    return (bool(bundle.get("combined_prediction", {}).get("fallback_used"))
            and request["preferred_provider"] in request["requests"])


class CombinedAdapter:
    def __init__(self, settings=None, *, captured=None, adapter_factory=None):
        self.settings = dict(settings or {})
        self.captured = captured
        self.adapter_factory = adapter_factory
        self.adapters = {}

    def _adapter(self, provider, runtime=None):
        if self.adapter_factory:
            return self.adapter_factory(provider, runtime)
        adapter = getattr(_module(provider), SPECS[provider][1])(config=runtime)
        if provider == "CSP5" and not runtime and "csp5_num_conformers" in self.settings:
            value = self.settings["csp5_num_conformers"]
            if type(value) is not int or not 1 <= value <= 8:
                raise CombinedPredictionError("Choose between one and eight CSP5 conformers.")
            adapter.config["num_conformers"] = value
        return adapter

    def prepare(self, molecule, solvent):
        from .structures import unlabeled_molecule
        preferred = preferred_provider(molecule)
        plain = unlabeled_molecule(molecule)   # the models take no isotope label: the unlabeled structure, atom for atom
        requests, errors, expected = {}, {}, {}
        for provider in (preferred, "nmrshiftdb2"):
            try:
                captured = (self.captured or {}).get("requests", {}).get(provider, {}).get("request", {}).get("runtime")
                adapter = self._adapter(provider, captured)
                try:
                    request, mapping, key = adapter.prepare(plain, solvent)
                    requests[provider] = {"request": request, "cache_key": key}
                except (RuntimeError, ValueError) as error:
                    if provider == "nmrshiftdb2" or OPEN_STEREO not in str(error):
                        raise
                    # its stereo is not drawn: each stereoisomer is asked for
                    isomers = [(smiles, adapter.prepare(isomer, solvent)) for smiles, isomer in stereoisomers(plain)]
                    if not isomers:
                        raise
                    request, mapping, key = isomers[0][1]
                    requests[provider] = {"request": request, "cache_key": key, "isomers": [
                        {"smiles": smiles, "request": prepared[0], "cache_key": prepared[2]} for smiles, prepared in isomers]}
                self.adapters[provider] = adapter
                expected[provider] = mapping
            except (RuntimeError, ValueError, ImportError, AttributeError) as error:
                errors[provider] = str(error)[:1000]
        request = {"workflow": WORKFLOW, "identity_key": molecule["identity_key"],
                   "mol_block": molecule["molblock"], "atom_ids": molecule.get("atom_ids", []),
                   "solvent": solvent, "preferred_provider": preferred,
                   "requests": requests, "unavailable": errors}
        return request, expected, input_hash(request)

    def validate_assets(self, cancelled):
        # Individual adapters verify pinned assets immediately before use. A
        # broken primary must still allow a valid reference fallback.
        self.cancelled = cancelled
        if cancelled.is_set():
            raise CombinedPredictionCancelled("Prediction cancelled.")

    def validate_result(self, result, request, expected):
        if not isinstance(result, dict) or not isinstance(result.get("combined_prediction"), dict):
            raise CombinedPredictionError("The saved combined prediction receipt is invalid.")
        metadata = result.get("combined_prediction", {})
        if (metadata.get("workflow") != WORKFLOW or result.get("identity_key") != request["identity_key"]
                or metadata.get("request_hash") != input_hash(request)):
            raise CombinedPredictionError("The saved combined prediction does not match this request.")
        provider = metadata.get("primary_provider")
        if provider not in self.adapters or provider not in request["requests"]:
            raise CombinedPredictionError("The saved primary model is unavailable for this request.")
        # Check assets even when reusing a saved receipt, then recheck atom links.
        import threading
        cancelled = getattr(self, "cancelled", threading.Event())
        try:
            self.adapters[provider].validate_assets(cancelled)
            isomers = request["requests"][provider].get("isomers")
            if isomers:   # each stereoisomer's own result, against its own request
                saved = (result.get("stereo_envelope") or {}).get("results") or []
                if len(saved) != len(isomers):
                    raise CombinedPredictionError("The saved stereoisomer predictions do not match this request.")
                for item, one in zip(isomers, saved):
                    self.adapters[provider].validate_result(one, item["request"], expected[provider])
            else:   # its own model's answer is for the unlabeled structure when the compound carries an isotope label
                own = request["requests"][provider]["request"]
                self.adapters[provider].validate_result(dict(result, identity_key=own["identity_key"]), own, expected[provider])
        except RuntimeError as error:
            if cancelled.is_set():
                raise CombinedPredictionCancelled("Prediction cancelled.") from None
            raise CombinedPredictionError(str(error)) from None
        reference = result.get("reference_crosscheck")
        if reference:
            adapter = self.adapters.get("nmrshiftdb2")
            if adapter is None:
                raise CombinedPredictionError("The saved reference check is unavailable for this request.")
            try:
                adapter.validate_assets(cancelled)
                adapter.validate_result(reference, request["requests"]["nmrshiftdb2"]["request"], expected["nmrshiftdb2"])
            except RuntimeError as error:
                if cancelled.is_set():
                    raise CombinedPredictionCancelled("Prediction cancelled.") from None
                raise CombinedPredictionError(str(error)) from None
        return result

    def run(self, request, expected, directory, cancelled, progress=None):
        preferred = request["preferred_provider"]
        results, errors = {}, dict(request.get("unavailable", {}))
        for provider in (preferred, "nmrshiftdb2"):
            if cancelled.is_set():
                raise CombinedPredictionCancelled("Prediction cancelled; no new result published.")
            if provider not in self.adapters:
                continue
            try:
                if progress:
                    progress(f"{provider}: " + ("checking reference environments" if provider == "nmrshiftdb2" else "predicting atom shifts"))
                adapter = self.adapters[provider]
                adapter.validate_assets(cancelled)
                captured = request["requests"][provider]["request"]
                isomers = request["requests"][provider].get("isomers")
                if isomers:
                    results[provider] = stereo_envelope(
                        [adapter.run(item["request"], expected[provider], Path(directory) / f"{SPECS[provider][0]}-{index}", cancelled,
                                     (lambda stage, name=provider: progress(f"{name}: {stage}")) if progress else None)
                         for index, item in enumerate(isomers)], [item["smiles"] for item in isomers], request["identity_key"])
                else:
                    results[provider] = adapter.run(captured, expected[provider], Path(directory) / SPECS[provider][0],
                        cancelled, (lambda stage, name=provider: progress(f"{name}: {stage}")) if progress else None)
            except (RuntimeError, ValueError) as error:
                if cancelled.is_set() or "Cancelled" in type(error).__name__:
                    raise CombinedPredictionCancelled("Prediction cancelled; no new result published.") from None
                errors[provider] = str(error)[:1000]
        if cancelled.is_set():
            raise CombinedPredictionCancelled("Prediction cancelled; no new result published.")
        reference_has_matches = any(results.get("nmrshiftdb2", {}).get("resonances", {}).values())
        if "nmrshiftdb2" in results and not reference_has_matches:
            errors["nmrshiftdb2"] = "No matching local reference environments for this structure."
        actual = preferred if preferred in results else "nmrshiftdb2"
        if actual not in results or actual == "nmrshiftdb2" and not reference_has_matches:
            raise CombinedPredictionError("; ".join(f"{name}: {reason}" for name, reason in errors.items())
                                          or "No supported local prediction is available.")
        bundle = deepcopy(results[actual])
        if bundle.get("identity_key") != request["identity_key"]:   # predicted without the compound's isotope labels
            bundle["identity_key"] = request["identity_key"]
            bundle.setdefault("limitations", []).append(
                "Predicted without its isotope labels, which move a shift by under 0.01 ppm.")
        bundle["combined_prediction"] = {
            "workflow": WORKFLOW, "request_hash": input_hash(request), "preferred_provider": preferred,
            "primary_provider": actual, "fallback_used": actual != preferred,
            "reference_state": "fallback" if actual == "nmrshiftdb2" else
                               ("completed" if reference_has_matches else "no-matches" if "nmrshiftdb2" in results else "unavailable"),
            "unavailable": errors,
            "interpretation": "Independent predictions and reference environments; no calibrated probability of presence.",
        }
        if actual != "nmrshiftdb2" and "nmrshiftdb2" in results:
            bundle["reference_crosscheck"] = results["nmrshiftdb2"]
            bundle["reference_agreement"] = reference_agreement(bundle, results["nmrshiftdb2"])
        return bundle
