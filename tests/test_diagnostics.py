import json
import socket

from reactionnmr.consult import PROVIDER
from reactionnmr.diagnostics import DEPENDENCIES, build_diagnostics
from reactionnmr.store import Store


def dependencies():
    return {name: {"available": True, "version": "fixture"} for name in DEPENDENCIES}


def vendors():
    return {"mnova": {"state": "available", "installations": [{"name": "mnova", "version": "fixture"}],
                      "license": {"state": "available", "available": True}}}


def capability(report, name):
    return next(row for row in report["capabilities"] if row["id"] == name)


def diagnose(store=None, **extra):
    return build_diagnostics(store, credential_probe=lambda provider: False,
                             vendor_probe=vendors, dependency_probe=dependencies, **extra)


def test_installed_product_does_not_establish_a_license():
    report = diagnose()
    assert report["vendors"]["mnova"]["state"] == "available"
    assert report["vendors"]["mnova"]["license"]["available"] is None
    assert report["live_operations_performed"] is False


def test_credential_errors_never_disclose_values_or_unfiltered_messages(monkeypatch):
    secret = "secret-value-that-must-never-be-exported"

    def fail(provider):
        raise RuntimeError(secret)

    report = build_diagnostics(credential_probe=fail, vendor_probe=vendors, dependency_probe=dependencies)
    assert secret not in json.dumps(report)
    assert report["credentials"][PROVIDER]["state"] == "unknown"
    assert report["credentials"][PROVIDER]["error_type"] == "RuntimeError"
    report = build_diagnostics(credential_probe=lambda provider: secret, vendor_probe=vendors, dependency_probe=dependencies)
    assert secret not in json.dumps(report)
    assert report["credentials"][PROVIDER]["present"] is None
    report = build_diagnostics(credential_probe=lambda provider: True, vendor_probe=vendors, dependency_probe=dependencies)
    assert report["credentials"][PROVIDER]["present"] is True


def test_diagnostics_opens_no_connection_and_reports_missing_modules(monkeypatch):
    def no_network(*args, **kwargs):
        raise AssertionError("Diagnostics cannot open a network connection")

    monkeypatch.setattr(socket.socket, "connect", no_network)
    installed = dependencies()
    installed["rdkit"]["available"] = False
    report = build_diagnostics(credential_probe=lambda provider: None, vendor_probe=vendors,
                               dependency_probe=lambda: installed)
    assert capability(report, "local-workflow")["state"] == "blocked"
    assert "rdkit" in capability(report, "local-workflow")["summary"]


def test_project_integrity_probe_reports_damage_without_chemical_data(tmp_path):
    with Store(tmp_path / "project") as store:
        digest = store.write_artifact(b"chemical-artifact-content", ".txt")
        store.artifact_path(digest).write_bytes(b"damaged")
        report = diagnose(store)
        assert capability(report, "project-artifacts")["state"] == "blocked"
        assert "chemical-artifact-content" not in json.dumps(report)
        assert report["project_health"]["artifact_hashes_verified"] is False
