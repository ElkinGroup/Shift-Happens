"""Fetch the pinned CSP5 program and model files into the prediction folder and write its manifest.

Runs on any platform with the standard library alone. CSP5 publishes Linux and macOS wheels only; the
compiled part is two peak-matching libraries that prediction never loads, so the Python files and
models of the Linux wheel are unpacked as they are. The result is the folder the application and the
installer carry: ``csp5/``, ``csp5-<version>.dist-info/`` and ``csp5.json``.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import time
import urllib.error
import urllib.request
import zipfile

try:        # check certificates as the computer itself does: Python's own check fails on some machines (an expired
    import truststore    # path in SourceForge's new Let's Encrypt chain) where the system's check passes
    truststore.inject_into_ssl()
except ImportError:
    pass

VERSION = "0.2.19"
WHEEL = "csp5-0.2.19-cp312-cp312-manylinux_2_17_x86_64.manylinux2014_x86_64.whl"
WHEEL_SHA256 = "fe7c5e1d7bf5deb3042cf94e78c26274d7b2f7cc179cde06bd3388488ac4aeb3"
MODEL_SHA256 = {"CSP5q-1H": "ddacc9b98ca71bd55820062f7f272c6ec1319ccfb35851de42f8878a31eed02c",
                "CSP5q-13C": "7664e6ddc1fb5848f14f842a41078df306f6e3b0972b80e134511e0c6033ee78"}
# Solvent-specific proton models, pinned to the hashes in the csp5 0.2.19 registry (Zenodo record below).
SOLVENT_MODEL_SHA256 = {
    "CSP5-1H-c2d2cl4": "dc2bd673c10e3fe2bc5ea9dc7afd69a57afd8f44e95a64479c5e418a653149ab",
    "CSP5-1H-c6d6": "1aef07904327f62f9fc04ade0a7afbabd76196674d68e8ae2b1af032b026730a",
    "CSP5-1H-cd2cl2": "561906f3bcdbb98d699388e9e8a73163b18203e902b61c00c12b8cb85cf3a28b",
    "CSP5-1H-cd3cn": "52997817c920ab3db2090d9d8774f6f8fd7e1004f374a3547b5b61fcfc3705d9",
    "CSP5-1H-cd3cocd3": "a255cb198c46fbfee39cb6facdd64eed51747ae50cab1d6f7c713a0d42593cbf",
    "CSP5-1H-cd3od": "967e78aba70afe78ff7be7a4c908b8e9150402ce4d12c3fd914de30e3577545d",
    "CSP5-1H-cf3co2d": "238e79803760a7a3b5d57f6b7eaa7e7a03a63dc333d5febb1ab5c79f194e053c",
    "CSP5-1H-d2o": "80c9e7768bb2e45dcdc5683203597ede950a4bc7aac059e560c6f9aeb5b77abd",
    "CSP5-1H-dmf-d7": "f947cb5c3e821d281af2719879d1551a33f6f096cdde991db2ed5de07c43074b",
    "CSP5-1H-dmso-d6": "ceca04380db56d151891995cb532ad272d5dfe0741f11d1d8695f87db10450dc",
    "CSP5-1H-pyridine-d5": "922d17c9f14673de03bdd92efe653eb3be847c370eecfcf1e249ec64644677bc",
    "CSP5-1H-thf-d8": "8055185d4ff25adc2f7b87636ae54bcf7da1503cb516c0697317f3b76f6ac8d6",
}
ZENODO_RECORD = "19486118"
DEFAULT_REPOSITORY = "ElkinGroup/Shift-Happens"
MODELS_TAG = "models-predictors-1"
# In the wheel but not used: the Linux libraries with their C sources, and the two models without quantiles.
LEFT_OUT = ("csp5/_native/src/", "csp5/models/CSP5-1H/", "csp5/models/CSP5-13C/")


def digest(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(chunk)
    return result.hexdigest()


WAITS = (0, 2, 5, 15, 30)    # seconds before each try


def fetch(url, target, expected):
    """Download ``url`` to ``target`` unless a file with the pinned hash is already there. A transfer that breaks off
    goes on from where it stopped (a byte range; <target>.download stays for the next run too), five tries with
    growing waits; a file with other bytes is fetched again from the start."""
    if target.is_file() and digest(target) == expected:
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_name(target.name + ".download")
    label = f"{target.parent.name}/{target.name}"
    for wait in WAITS:
        time.sleep(wait)
        start = partial.stat().st_size if partial.exists() else 0
        request = urllib.request.Request(url, headers={"User-Agent": "ShiftHappens-setup/1",
                                                       **({"Range": f"bytes={start}-"} if start else {})})
        try:
            with urllib.request.urlopen(request, timeout=120) as response, \
                    partial.open("ab" if start and response.status == 206 else "wb") as stream:
                print(f"Downloading {label}" + (f" from {start / 1e6:.0f} MB" if stream.tell() else ""), flush=True)
                length = response.headers.get("Content-Length")
                end = stream.tell() + int(length) if length else None
                while block := response.read(8 * 1024 * 1024):
                    stream.write(block)
                    print(f"{label}: {stream.tell() / 1e6:.0f} MB", flush=True)
                if end is not None and stream.tell() < end:
                    raise ConnectionError("the transfer ended early")
        except urllib.error.HTTPError as error:
            if error.code == 416:            # the part is longer than the file: start again
                partial.unlink(missing_ok=True)
            elif error.code in (401, 403, 404, 410):
                break
            continue
        except OSError as error:             # timeouts and dropped connections
            print(f"Retrying {label} ({type(error).__name__})", flush=True)
            continue
        if digest(partial) == expected:
            partial.replace(target)
            return
        partial.unlink()
    raise RuntimeError(f"Could not download a file with its pinned checksum: {url}")


def fetch_first(urls, target, expected):
    """Try each URL in order until one yields ``target`` with the pinned SHA-256."""
    last = None
    for url in urls:
        try:
            fetch(url, target, expected)
            return
        except RuntimeError as error:
            last = error
    raise last or RuntimeError(f"Could not download {target.name}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parent.parent / ".local" / "prediction")
    parser.add_argument("--repository", default=os.environ.get("SHIFT_HAPPENS_RELEASE_REPO") or DEFAULT_REPOSITORY,
                        help="GitHub OWNER/REPO hosting the models-predictors-1 release")
    options = parser.parse_args()
    root = options.root.resolve()
    gh_base = f"https://github.com/{options.repository}/releases/download/{MODELS_TAG}"
    wheel = root.parent / "prediction-downloads" / WHEEL
    if not wheel.is_file() or digest(wheel) != WHEEL_SHA256:
        try:
            fetch(f"{gh_base}/{WHEEL}", wheel, WHEEL_SHA256)
        except RuntimeError:
            with urllib.request.urlopen(f"https://pypi.org/pypi/csp5/{VERSION}/json", timeout=90) as response:
                url = next(item["url"] for item in json.load(response)["urls"] if item["filename"] == WHEEL)
            fetch(url, wheel, WHEEL_SHA256)
    shutil.rmtree(root / f"csp5-{VERSION}.dist-info", ignore_errors=True)
    with zipfile.ZipFile(wheel) as archive:
        for name in archive.namelist():
            if (not name.startswith(("csp5/", f"csp5-{VERSION}.dist-info/")) or ".." in name.split("/")
                    or name.endswith(("/", ".so")) or name.startswith(LEFT_OUT)):
                continue
            target = root / name
            target.parent.mkdir(parents=True, exist_ok=True)
            with archive.open(name) as source, target.open("wb") as stream:
                shutil.copyfileobj(source, stream, 1024 * 1024)
    for model, expected in SOLVENT_MODEL_SHA256.items():
        fetch_first([f"{gh_base}/{model}.pt", f"https://zenodo.org/api/records/{ZENODO_RECORD}/files/{model}.pt/content"],
                    root / "csp5" / "models" / model / "best_model.pt", expected)
    assets = {path.relative_to(root).as_posix(): digest(path) for path in sorted((root / "csp5").rglob("*"))
              if path.is_file() and "__pycache__" not in path.parts and path.suffix != ".pyc"}
    for model, expected in {**MODEL_SHA256, **SOLVENT_MODEL_SHA256}.items():
        if assets.get(f"csp5/models/{model}/best_model.pt") != expected:
            raise RuntimeError("Model file is absent or differs from its pin: " + model)
    manifest = {"schema_version": 2, "csp5_version": VERSION, "model_sha256": MODEL_SHA256,
                "solvent_model_sha256": SOLVENT_MODEL_SHA256, "asset_sha256": assets, "device": "cpu",
                "threads": 4, "seed": 2026, "num_conformers": 1, "max_iterations": 1000,
                "temperature_k": 298.15, "timeout_seconds": 300}
    temporary = root / "csp5.json.new"
    temporary.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    temporary.replace(root / "csp5.json")
    size = sum((root / name).stat().st_size for name in assets)
    print(f"CSP5 {VERSION} ready in {root}: {len(assets)} files, {size / 1e6:.0f} MB, "
          f"{len(SOLVENT_MODEL_SHA256)} solvent-specific proton models.", flush=True)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, RuntimeError, StopIteration, zipfile.BadZipFile) as error:
        print(f"CSP5 setup failed: {error}", file=sys.stderr)
        raise SystemExit(1)
