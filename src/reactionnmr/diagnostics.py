"""Read-only setup diagnostics with no provider jobs or credential disclosure.

Installation, companion-module availability, qualified operation scopes and
license availability are deliberately separate facts. Run this on a worker.
"""
from __future__ import annotations

from collections import Counter
from datetime import datetime, timezone
import importlib.metadata
import importlib.util
from pathlib import Path
import platform
import plistlib
from typing import Any, Callable

from . import machine

DEPENDENCIES = {
    "numpy": "numpy", "PySide6": "PySide6", "pyqtgraph": "pyqtgraph",
    "rdkit": "rdkit", "keyring": "keyring", "contourpy": "contourpy",
}


def inspect_dependencies() -> dict[str, dict[str, Any]]:
    result = {}
    for distribution, module in DEPENDENCIES.items():
        try:
            available = importlib.util.find_spec(module) is not None
        except (ImportError, ValueError, AttributeError):
            available = False
        try:
            version = importlib.metadata.version(distribution)
        except importlib.metadata.PackageNotFoundError:
            version = None
        result[distribution] = {"module": module, "available": available, "version": version,
                                "state": "available" if available else "missing",
                                "check": "Module discovery; imports and live APIs were not exercised"}
    return result


def _unknown_vendor() -> dict[str, Any]:
    return {"state": "unknown", "installations": [], "probe": "not inspected",
            "license": {"state": "unknown", "available": None,
                        "summary": "No licensed vendor operation or supported license query was exercised."}}


def inspect_vendors() -> dict[str, dict[str, Any]]:
    """Inspect installed MestReNova metadata without starting it."""
    result = {"mnova": _unknown_vendor()}
    system = platform.system()
    if system == "Windows":
        import winreg

        inspected = False
        roots = [
            (winreg.HKEY_LOCAL_MACHINE, r"SOFTWARE\Microsoft\Windows\CurrentVersion\Uninstall"),
            (winreg.HKEY_LOCAL_MACHINE, r"SOFTWARE\WOW6432Node\Microsoft\Windows\CurrentVersion\Uninstall"),
            (winreg.HKEY_CURRENT_USER, r"SOFTWARE\Microsoft\Windows\CurrentVersion\Uninstall"),
        ]
        for hive, location in roots:
            try:
                parent = winreg.OpenKey(hive, location, 0, winreg.KEY_READ)
            except OSError:
                continue
            with parent:
                inspected = True
                for index in range(min(winreg.QueryInfoKey(parent)[0], 10000)):
                    try:
                        with winreg.OpenKey(parent, winreg.EnumKey(parent, index)) as entry:
                            name = winreg.QueryValueEx(entry, "DisplayName")[0]
                            if not isinstance(name, str):
                                continue
                            lower = name.lower()
                            if not any(part in lower for part in ("mestrelab", "mestrenova", "mnova")):
                                continue
                            provider = "mnova"
                            values = {"name": name, "version": None, "install_location": None}
                            for field, registry_name in (("version", "DisplayVersion"), ("install_location", "InstallLocation")):
                                try:
                                    value = winreg.QueryValueEx(entry, registry_name)[0]
                                    values[field] = value if isinstance(value, str) else None
                                except OSError:
                                    pass
                            if values not in result[provider]["installations"]:
                                result[provider]["installations"].append(values)
                    except OSError:
                        continue
        for row in result.values():
            row["state"] = "available" if row["installations"] else "not_detected" if inspected else "unknown"
            row["probe"] = "Windows uninstall registry (read-only)"
    elif system == "Darwin":
        for provider, names in (("mnova", ("MestReNova.app", "Mnova.app")),):
            for directory in (Path("/Applications"), Path.home() / "Applications"):
                for name in names:
                    path = directory / name / "Contents" / "Info.plist"
                    try:
                        information = plistlib.loads(path.read_bytes())
                    except (OSError, ValueError, plistlib.InvalidFileException):
                        continue
                    result[provider]["installations"].append({
                        "name": name, "version": information.get("CFBundleShortVersionString", information.get("CFBundleVersion")),
                        "install_location": str(path.parent.parent),
                    })
            result[provider]["state"] = "available" if result[provider]["installations"] else "not_detected"
            result[provider]["probe"] = "Known application bundles (read-only); custom install locations may be missed"
    else:
        for row in result.values():
            row["probe"] = "Automatic vendor inventory is available on Windows/macOS only"
    for provider, row in result.items():
        row["summary"] = (f"{provider} installed-product metadata detected; runtime and licensing remain separate checks."
                          if row["installations"] else f"{provider} installation not detected by this probe; custom installations and native-host APIs remain possible.")
    return result


def _credential_presence(provider: str, probe: Callable[[str], bool | None] | None) -> dict[str, Any]:
    try:
        if probe is not None:
            present = probe(provider)
            if present is not None and type(present) is not bool:
                raise TypeError("Presence probes must return Boolean or unknown")
        else:
            import keyring

            backend = keyring.get_keyring()
            if not type(backend).__module__.startswith(("keyring.backends.Windows", "keyring.backends.macOS")):
                return {"state": "unknown", "present": None, "code": "os_credential_backend_unavailable",
                        "summary": "A supported OS credential-store backend is not available."}
            # Secrets exist only in this local expression; no value or exception
            # text is copied into reports, logs, project files or return values.
            present = bool(keyring.get_password("reactionnmr-bridge", provider))
        return {"state": "present" if present else "missing" if present is False else "unknown",
                "present": present, "summary": "Credential presence checked; no authentication or account credit query performed."}
    except Exception as error:
        return {"state": "unknown", "present": None, "code": "credential_probe_failed",
                "error_type": type(error).__name__, "summary": "Credential-store presence could not be checked."}


def build_diagnostics(
    store: Any = None, *, credential_probe: Callable[[str], bool | None] | None = None,
    vendor_probe: Callable[[], dict] | None = None,
    dependency_probe: Callable[[], dict] | None = None,
    verify_artifacts: bool = False,
) -> dict[str, Any]:
    """Return secret-free structured rows for Setup UI or diagnostic JSON export.

    Probes are injectable for deterministic regression tests. No provider or
    licensed native operation is submitted, no key is written, and installation
    is never interpreted as a license, an API qualification or account credit.
    """
    dependencies = (dependency_probe or inspect_dependencies)()
    vendors = (vendor_probe or inspect_vendors)()
    vendors.setdefault("mnova", _unknown_vendor())
    # Inventory cannot establish a live license, even if a third-party
    # inventory source reports a license-shaped installed component name.
    vendors["mnova"]["license"] = _unknown_vendor()["license"]
    from .consult import PROVIDER
    credentials = {PROVIDER: _credential_presence(PROVIDER, credential_probe)}
    settings = store.list("settings")[0] if store is not None and store.list("settings") else {}
    capabilities: list[dict[str, Any]] = []
    issues: list[dict[str, Any]] = []

    def capability(identifier, state, summary, recovery="", details=None):
        row = {"id": identifier, "state": state, "summary": summary, "recovery": recovery,
               "details": details or {}}
        capabilities.append(row)
        if state in {"missing", "unknown", "blocked"}:
            issues.append({"code": identifier, "state": state, "summary": summary, "recovery": recovery})

    missing = [name for name in DEPENDENCIES if not dependencies.get(name, {}).get("available", False)]
    capability("local-workflow", "blocked" if missing else "available",
               "Missing companion dependencies: " + ", ".join(missing) if missing else
               "Structure/spectrum import and report export are available.",
               "Install the project dependencies in the application environment." if missing else "")
    from .adapters.combined import combined_runtime_status
    combined = combined_runtime_status(settings)
    for name, state in combined["models"].items():
        capability("combined-" + name.lower(), "configured" if state.get("available") else "missing",
                   state.get("reason", "Local runtime status unknown"),
                   "Reinstall Shift Happens; in a source checkout see docs/develop.md.",
                   {"cloud_required": False, "runtime": state})
    health = None
    if store is not None:
        recovery = store.inspect_recovery(verify_hashes=verify_artifacts)
        artifact_states = {state: len(values) for state, values in recovery.get("artifacts", {}).items()}
        unfinished = recovery.get("unfinished_jobs", [])
        health = {"analysis_revision": store.revision, "artifact_counts": artifact_states,
                  "unfinished_job_states": dict(Counter(job.get("state", "unknown") for job in unfinished)),
                  "artifact_hashes_verified": verify_artifacts}
        if any(artifact_states.get(state, 0) for state in ("missing", "corrupt", "unregistered")):
            capability("project-artifacts", "blocked", "Project artifact repair is needed; scientific originals must be restored rather than silently replaced.",
                       "Inspect the recovery report and restore verified immutable artifacts.", artifact_states)
    return {"schema_version": 1, "generated_at": datetime.now(timezone.utc).isoformat(),
            "platform": {"system": platform.system(), "release": platform.release(), "python": platform.python_version()},
            "computer": machine.summary(),   # its memory, what is free of it, and the choices the app makes by it
            "dependencies": dependencies, "vendors": vendors, "credentials": credentials,
            "capabilities": capabilities, "issues": issues, "project_health": health,
            "live_operations_performed": False,
            "privacy": "Credential values, structures, spectral arrays and unfiltered exception messages are excluded."}
