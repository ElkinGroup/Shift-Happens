"""Deterministic protocol fixtures exercise routing and failover, not accuracy."""
from copy import deepcopy
import threading

import pytest

from reactionnmr.adapters.combined import (CombinedAdapter, CombinedPredictionError,
    CombinedPredictionCancelled, reference_agreement)
from reactionnmr.adapters.structures import normalize_structure
from reactionnmr.models import input_hash


def molecule(smiles="CCO"):
    mol = normalize_structure(smiles)
    return {"molblock": mol.molblock, "identity_key": mol.identity_key, "atom_ids": list(mol.atom_ids)}


class ProtocolAdapter:
    def __init__(self, provider, runs, failures, revision):
        self.provider, self.runs, self.failures, self.revision = provider, runs, failures, revision

    def prepare(self, mol, solvent):
        request = {"identity_key": mol["identity_key"], "runtime": {"test_revision": self.revision},
                   "provider": self.provider, "solvent": solvent}
        return request, {"fixture_only": True}, input_hash(request)

    def validate_assets(self, cancelled):
        if cancelled.is_set():
            raise CombinedPredictionCancelled("Cancelled fixture")

    def validate_result(self, bundle, request, expected):
        assert expected["fixture_only"] and bundle["identity_key"] == request["identity_key"]
        assert bundle["provider"] == self.provider

    def run(self, request, expected, directory, cancelled, progress):
        self.runs.append(self.provider)
        if self.provider in self.failures:
            raise RuntimeError(self.failures[self.provider])
        row = {"atom_ids": ["test-hydrogen"], "provider_indices": [3], "shift_ppm": 1.2}
        if self.provider == "nmrshiftdb2":
            row.update(ppm_range=[1.0, 1.5], reference_details={"sphere_depth": 4,
                "sample_count": 12, "stereo_used": False})
        return {"provider": self.provider, "identity_key": request["identity_key"],
                "resonances": {"1H": [row]}, "raw_response": {"fixture_only": True}}


def adapter(failures=None, unavailable=None, revision=1):
    runs = []
    def factory(provider, runtime):
        if provider in (unavailable or []):
            raise RuntimeError("Explicit unavailable fixture")
        return ProtocolAdapter(provider, runs, failures or {}, revision)
    return CombinedAdapter(adapter_factory=factory), runs


def test_keeps_primary_and_reference_separate_with_mapped_agreement(tmp_path):
    combined, runs = adapter()
    request, expected, _ = combined.prepare(molecule(), "chloroform")
    output = combined.run(request, expected, tmp_path, threading.Event())
    assert runs == ["CSP5", "nmrshiftdb2"]
    assert output["provider"] == "CSP5" and output["resonances"]["1H"][0]["shift_ppm"] == 1.2
    assert output["reference_crosscheck"]["resonances"]["1H"][0]["ppm_range"] == [1.0, 1.5]
    match = output["reference_agreement"]["1H"][0]
    assert match["inside_reference_range"] and match["reference_details"]["sample_count"] == 12
    assert not output["combined_prediction"]["fallback_used"]
    combined.validate_result(output, request, expected)
    bad = deepcopy(output)
    bad["identity_key"] = "wrong-identity"
    with pytest.raises(CombinedPredictionError):
        combined.validate_result(bad, request, expected)


@pytest.mark.parametrize("failures,unavailable", [({"CSP5": "Optimization did not converge"}, []), ({}, ["CSP5"])])
def test_reference_fallback_retains_primary_failure_and_actual_provider(tmp_path, failures, unavailable):
    combined, _ = adapter(failures, unavailable)
    request, expected, _ = combined.prepare(molecule(), "chloroform")
    output = combined.run(request, expected, tmp_path, threading.Event())
    assert output["provider"] == "nmrshiftdb2"
    assert output["combined_prediction"]["fallback_used"]
    assert "CSP5" in output["combined_prediction"]["unavailable"]
    combined.validate_result(output, request, expected)


def test_reference_failure_keeps_valid_model_with_explicit_unavailable_check(tmp_path):
    combined, _ = adapter({"nmrshiftdb2": "No matching reference environments"})
    request, expected, _ = combined.prepare(molecule(), "chloroform")
    output = combined.run(request, expected, tmp_path, threading.Event())
    assert output["provider"] == "CSP5" and "reference_crosscheck" not in output
    assert output["combined_prediction"]["reference_state"] == "unavailable"


def test_missing_b_model_cannot_silently_use_csp5(tmp_path):
    combined, runs = adapter(unavailable=["NMRNet", "nmrshiftdb2"])
    request, expected, _ = combined.prepare(molecule("CB(O)O"), "chloroform")
    with pytest.raises(CombinedPredictionError, match="NMRNet"):
        combined.run(request, expected, tmp_path, threading.Event())
    assert runs == []


def test_model_version_changes_cache_and_cancellation_prevents_output(tmp_path):
    first, _ = adapter(revision=1)
    second, runs = adapter(revision=2)
    mol = molecule()
    _, _, old_key = first.prepare(mol, "chloroform")
    request, expected, new_key = second.prepare(mol, "chloroform")
    assert old_key != new_key
    cancelled = threading.Event()
    cancelled.set()
    with pytest.raises(CombinedPredictionCancelled):
        second.run(request, expected, tmp_path, cancelled)
    assert runs == []


def test_no_reference_atom_match_does_not_invent_agreement():
    primary = {"resonances": {"1H": [{"atom_ids": ["source-a"], "shift_ppm": 2.0}]}}
    reference = {"resonances": {"1H": [{"atom_ids": ["different-b"], "shift_ppm": 2.0}]}}
    assert reference_agreement(primary, reference) == {"1H": []}


def test_a_structure_without_its_double_bond_geometry_is_predicted_as_each_isomer_and_judged_on_their_envelope(tmp_path):
    from reactionnmr.adapters.combined import stereoisomers

    unmarked = molecule("CC(C)N(C=CC(=O)c1ccccc1)C(C)C")   # an enaminone drawn without E or Z
    isomers = stereoisomers(unmarked)
    assert sorted("/C=C\\" in smiles for smiles, _ in isomers) == [False, True]   # E and Z, atom ids kept
    assert all(record["atom_ids"] == unmarked["atom_ids"] for _, record in isomers)
    shifts = {record["identity_key"]: 1.0 + 0.6 * ("/C=C\\" in smiles) for smiles, record in isomers}

    class Refusing(ProtocolAdapter):
        def prepare(self, mol, solvent):
            if self.provider == "CSP5" and mol["identity_key"] == unmarked["identity_key"]:
                raise RuntimeError("Specify stereochemistry before CSP5 geometry prediction.")
            return super().prepare(mol, solvent)

        def run(self, request, expected, directory, cancelled, progress):
            result = super().run(request, expected, directory, cancelled, progress)
            if self.provider == "CSP5":
                result["resonances"]["1H"][0].update(shift_ppm=shifts[request["identity_key"]], uncertainty_ppm=0.1)
            return result

        def validate_result(self, bundle, request, expected):
            assert bundle["provider"] == self.provider

    runs = []
    combined = CombinedAdapter(adapter_factory=lambda provider, runtime: Refusing(provider, runs, {}, 1))
    request, expected, _ = combined.prepare(unmarked, "chloroform")
    output = combined.run(request, expected, tmp_path, threading.Event())
    row = output["resonances"]["1H"][0]
    assert runs.count("CSP5") == 2 and not output["combined_prediction"]["fallback_used"]
    assert sorted(row["isomer_shifts"]) == [1.0, 1.6] and row["shift_ppm"] == 1.3
    assert row["uncertainty_ppm"] == pytest.approx(0.4)   # its own 0.1 widened by half the spread: either isomer fits
    assert output["identity_key"] == unmarked["identity_key"] and len(output["stereo_envelope"]["isomers"]) == 2
    combined.validate_result(output, request, expected)


def test_a_15n_labeled_compound_is_predicted_unlabeled_atom_for_atom_and_keeps_its_own_identity(tmp_path):
    combined, runs = adapter()
    labeled = molecule("CC(=O)[15NH2]")
    request, expected, _ = combined.prepare(labeled, "chloroform")
    asked = request["requests"]["CSP5"]["request"]["identity_key"]
    assert asked == molecule("CC(N)=O")["identity_key"] != labeled["identity_key"]   # the models never see the label
    output = combined.run(request, expected, tmp_path, threading.Event())
    assert output["identity_key"] == labeled["identity_key"] and any("isotope" in line for line in output["limitations"])
    combined.validate_result(output, request, expected)
