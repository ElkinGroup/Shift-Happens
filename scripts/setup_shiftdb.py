"""Fetch the pinned nmrshiftdb2 reference jars and a Java runtime into the prediction folder.

Runs on Windows, Linux and Apple-silicon macOS with the standard library alone. The jars are the same on every
platform; the small bridge class comes compiled beside this script (bridge/, pinned with its source), so only a Java
runtime is fetched and kept beside the jars; after a change to the bridge's source a Temurin JDK compiles it.
The result is what the application and the installer carry: ``shiftdb/`` and ``shiftdb.json``.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import tarfile
import time
import urllib.error
import urllib.request
from zipfile import ZipFile

try:        # check certificates as the computer itself does: Python's own check fails on some machines (an expired
    import truststore    # path in SourceForge's new Let's Encrypt chain) where the system's check passes
    truststore.inject_into_ssl()
except ImportError:
    pass

REVISION = "2665"
BASE = f"https://svn.code.sf.net/p/nmrshiftdb2/code/!svn/bc/{REVISION}/trunk"
TEMURIN_8 = "https://github.com/adoptium/temurin8-binaries/releases/download/jdk8u504-b01/"
TEMURIN_17 = "https://github.com/adoptium/temurin17-binaries/releases/download/jdk-17.0.21.1%2B2/"
# Per platform: the JDK that compiles the bridge (archive URL and SHA-256), where the Java runtime that ships comes
# from (the JDK's own "jre" folder, or a runtime archive of its own), the runtime's launcher and virtual machine, and
# its class library, which is pinned with them. Temurin has no Java 8 for macOS on Apple silicon; there Java 17 runs the
# same jars, and on the shipped example's 11 molecules it gave the same 22 answers as Java 8 (2026-11-22).
JAVA = {
    "win32": {"jdk": (TEMURIN_8 + "OpenJDK8U-jdk_x64_windows_hotspot_8u504b01.zip",
                      "ea43d46ede95b51e44a12c66711706cddc762e0a766c54bccea18954e902b2aa"),
              "runtime": "jre", "launcher": "bin/java.exe", "machine": "bin/server/jvm.dll", "library": "lib/rt.jar",
              "classes": "java8", "jre": (TEMURIN_8 + "OpenJDK8U-jre_x64_windows_hotspot_8u504b01.zip",
                                         "82e2cdc6693737c5998445b31f69668fa0da77c7705121053f6508ac84961123")},
    "linux": {"jdk": (TEMURIN_8 + "OpenJDK8U-jdk_x64_linux_hotspot_8u504b01.tar.gz",
                      "9c70e102f527ac674ac2fe9c7d47b9a04e2d19842ba5ab8e9b33f368bbadfaea"),
              "runtime": "jre", "launcher": "bin/java", "machine": "lib/amd64/server/libjvm.so", "library": "lib/rt.jar",
              "classes": "java8", "jre": (TEMURIN_8 + "OpenJDK8U-jre_x64_linux_hotspot_8u504b01.tar.gz",
                                         "52dcd578baca1d3e449ea86768a9129c0ee04d7b22565695498353cc66940c61")},
    "darwin-arm64": {"jdk": (TEMURIN_17 + "OpenJDK17U-jdk_aarch64_mac_hotspot_17.0.21.1_2.tar.gz",
                             "2a88ccb044a8fb00957be93245da6357c11b55717511509d147cbcc5d93b2109"),
                     "runtime": (TEMURIN_17 + "OpenJDK17U-jre_aarch64_mac_hotspot_17.0.21.1_2.tar.gz",
                                 "398046289ca1acef2d3800d74c55a31f08b2fee32a17ee7c1c4e4ad7489f8311"),
                     "launcher": "bin/java", "machine": "lib/server/libjvm.dylib", "library": "lib/modules",
                     "javac": ["--release", "8"], "classes": "java17"},
    # Intel Macs: the same Java 17 release, so the same runtime as on Apple silicon (Temurin's .sha256.txt files).
    "darwin-x86_64": {"jdk": (TEMURIN_17 + "OpenJDK17U-jdk_x64_mac_hotspot_17.0.21.1_2.tar.gz",
                              "63a1469b52a8063a9f70e539f815093f3a33ef71e6f901b5f43545dbe4e72858"),
                      "runtime": (TEMURIN_17 + "OpenJDK17U-jre_x64_mac_hotspot_17.0.21.1_2.tar.gz",
                                  "5b92ba9954ca63470e896cb50acd17c94dc95d03208803617d04dc53ea2c845b"),
                      "launcher": "bin/java", "machine": "lib/server/libjvm.dylib", "library": "lib/modules",
                      "javac": ["--release", "8"], "classes": "java17"},
}
# The bridge's classes as each JDK above compiles ShiftdbBridge.java (bridge/<set>/ beside this script; 2026-11-30:
# Windows' and Linux' JDK 8 give the same bytes, and the source below gives them again): with them a JDK is not
# downloaded only to compile, and the runtime alone is (40 MB instead of 107 MB on Windows; on a Mac no 186 MB JDK).
# The source pin is the SHA-256 of ShiftdbBridge.java with LF line ends; a changed source is compiled as before.
BRIDGE_SOURCE = "4a68cb4f61e1b42e71fecfe4b62ae3a0e01e0da2a8a7b37c6607bf3907cc6104"
BRIDGE_CLASSES = {
    "java8": {"ShiftdbBridge.class": "c04638ed812ccb5f838885881913b7430127764fac0c7411031bd83999e243d7",
              "ShiftdbBridge$Match.class": "93eaf4beea146e376132150f88c64eb67b3b2b6924c7d476c8528675b9c53f80"},
    "java17": {"ShiftdbBridge.class": "4e2afde4d42d828e8bbf6587930287ad79b349f86a8b3b1906f3c9da90021f43",
               "ShiftdbBridge$Match.class": "c8d774586c5f9c14b601741e611c11b4c1eca6087cd052a47ed5cdc044326eb5"},
}
PINNED = {
    "predictorh.jar": "529e2c89279aaafcf63347460775693d0ff5120d17dae051e31b9e55f6d1e67d",
    "predictorc.jar": "e3c3365fb3ffdccd79bb1c39c457c2486e6170f88eeaca5f36c09587950a5090",
    "nmrshiftdb2datalicense.txt": "00322cc450c2e53e305c082e1ab7454f108b7df51c0dbee0a07932666b245516",
    "cdk-interfaces.jar": "6617ae352e62e175d4514ee1bb68150c2b9aa2bb4770551fb7ffb0d9638481ef",
    "cdk-io.jar": "7ec0fbff1de86b64ff2e2ace7de2f419c1708eb50c08a182facf4e698c4349e8",
    "cdk-ioformats.jar": "eb673726c6a13814799f79a994f1ab7579441ffa399194e00a2c8938cf760a03",
    "cdk-core.jar": "f85e8ba90eeda46433aa517b00cbd7ce7a727713ca666c8d25af4f1e3fa981a5",
    "cdk-data.jar": "ce51a199b1b7d42a224883badfef26ee067d8df831116c7dd7de06150bd2a322",
    "cdk-standard.jar": "eea7127be6e36898a33fb10eaf054078c756547f057acd55edf485f1906cc4bb",
    "cdk-sdg.jar": "0ec91bcd0ce981772add29b93609ab494085715a03b0c55271dbfd278a260a63",
    "cdk-valencycheck.jar": "1efc12b69c38e4810fcfbfe470d6cce66cfd60faeac52360a97c3f43cb2c87db",
    "cdk-atomtype.jar": "4973fe22d96fc19e54f7bfae7d699cf841d0ec57231f9fb9d214603519ff6b98",
    "cdk-legacy.jar": "ea701504075cc3962368a67901856097bf9193b0d4423eaf1eee6b888335e30d",
    "cdk-smiles.jar": "dec2aaf9aca6e7500e7d1c0fd55543311917af9a6fd9ebe65fbeaceb65e20c51",
    "cdk-ctab.jar": "b8176606721458e65226a64701eb98405f89cc1135c30e5e5841ee63e227a0a4",
    "vecmath1.2-1.14.jar": "e3d62795e880a191833689e7d33bc64bc5d304bb9e184a3ba20fe52e9be32f4f",
    "jgrapht.jar": "642d0a724dcd41af22d79a3fd8faa72110c7992043551da14f035bc7461a535f",
    "guava-17.0.jar": "8c36a80ea613d0b6b8040a17cf837c5bbe3677bc1b06a058a6c174fdb787ebbc",
    "beam-core-1.3.3.jar": "01b59d1a59ef1f0298066727fbdb3e528538f9b6726e94227def3b635567d47c",
    "beam-func-1.3.3.jar": "e25874dbbc1283c38ea2da284d0d7f9e986cad178e2f64ee98c8ba8535ad76f4",
    "cdk-qsaratomic.jar": "6a2c31ed62a9e31410a16365288a9d6b72fe0b3b9ec340f3e334b8da1405de98",
    "cdk-qsar.jar": "e6078b4bb4f766e1e4897a8509408400882e16e1a07ec927fbe2b74d873104c1",
    "cdk-qsarmolecular.jar": "65e40243ae2f5a8f22d1b1c4fa2ea53adc5bd61e96d2980dd34c2ebd823c16cb",
    "cdk-isomorphism.jar": "b37a25588db7e9fcfa6b6e6f172781022057e33b1d8e9cc5857d1f5e9699c92f",
    "cdk-annotation.jar": "38bfc8bc4a4fd6c3b983579209452dd9717dd94eb88c26f07a80568d12d84452",
}
DEPENDENCIES = [name for name in PINNED if name.endswith(".jar") and not name.startswith("predictor")]


def digest(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            value.update(chunk)
    return value.hexdigest()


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


def unpacked(url, checksum, downloads, launcher):
    """Download a pinned Java archive, unpack it into a folder of its own and return the Java home inside it."""
    archive = downloads / url.rsplit("/", 1)[1]
    fetch(url, archive, checksum)
    folder = downloads / archive.name.removesuffix(".zip").removesuffix(".tar.gz")
    if not folder.is_dir():
        partial = folder.with_name(folder.name + ".part")
        shutil.rmtree(partial, ignore_errors=True)
        if archive.suffix == ".zip":
            with ZipFile(archive) as packed:
                packed.extractall(partial)
        else:
            with tarfile.open(archive) as packed:
                packed.extractall(partial, filter="data")
        partial.replace(folder)
    # The home holds bin/<launcher> beside lib/; a JDK 8 holds a second one in jre/, the shorter path is the JDK's.
    return min((path.parent.parent for path in folder.rglob(Path(launcher).name) if path.parent.name == "bin"),
               key=lambda home: len(home.parts))


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parent.parent / ".local" / "prediction")
    parser.add_argument("--repository", default=None,
                        help="accepted for CLI compatibility (unused; nmrshiftdb2 jars are fetched directly from upstream SourceForge)")
    options = parser.parse_args()
    system = f"darwin-{platform.machine()}" if sys.platform == "darwin" else sys.platform
    if system not in JAVA:
        parser.error(f"No Java is pinned for {system}; add one to JAVA in this script.")
    java = JAVA[system]
    root = options.root.resolve()
    folder, downloads = root / "shiftdb", root.parent / "prediction-downloads"
    folder.mkdir(parents=True, exist_ok=True)

    def download(item):
        name, checksum = item
        suffix = f"snapshots/{name}" if name.startswith("predictor") or name.endswith("license.txt") else f"nmrshiftdb2/lib/{name}"
        fetch(f"{BASE}/{suffix}", folder / name, checksum)

    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(download, PINNED.items()))
    launcher, machine = java["launcher"], java["machine"]
    here = Path(__file__).resolve().parent
    shipped, classes = here / "bridge" / java["classes"], BRIDGE_CLASSES[java["classes"]]
    precompiled = (hashlib.sha256((here / "ShiftdbBridge.java").read_bytes().replace(b"\r\n", b"\n")).hexdigest()
                   == BRIDGE_SOURCE and all((shipped / name).is_file() and digest(shipped / name) == checksum
                                            for name, checksum in classes.items()))
    for old in folder.glob("ShiftdbBridge*.class"):
        old.unlink()
    if precompiled:
        for name in classes:
            shutil.copyfile(shipped / name, folder / name)
        source = unpacked(*java.get("jre", java["runtime"]), downloads, launcher)
        home = source
    else:
        home = unpacked(*java["jdk"], downloads, launcher)
        source = home / java["runtime"] if isinstance(java["runtime"], str) else unpacked(*java["runtime"], downloads, launcher)
        classpath = os.pathsep.join([str(folder / "predictorh.jar"), *[str(folder / name) for name in DEPENDENCIES]])
        subprocess.run([str(home / "bin" / Path(launcher).name.replace("java", "javac")), *java.get("javac", []),
                        "-classpath", classpath, "-d", str(folder), str(here / "ShiftdbBridge.java")], check=True)
    # The bridge is combined with the AGPL predictor in one Java process, so its source ships with the classes.
    shutil.copyfile(Path(__file__).resolve().parent / "ShiftdbBridge.java", folder / "ShiftdbBridge.java")
    shutil.rmtree(folder / "jre", ignore_errors=True)
    shutil.copytree(source, folder / "jre", symlinks=True)
    notices = folder / "licenses"
    notices.mkdir(exist_ok=True)
    for name in ("predictorh.jar", *DEPENDENCIES):
        with ZipFile(folder / name) as jar:
            for member in jar.namelist():
                leaf = Path(member).name
                if leaf.lower().startswith(("license", "notice", "copying")) and not member.endswith("/"):
                    (notices / f"{name}-{leaf}").write_bytes(jar.read(member))
    for name, kept in (("LICENSE", "OpenJDK-LICENSE.txt"), ("THIRD_PARTY_README", "OpenJDK-THIRD-PARTY.txt")):
        if (home / name).is_file():      # Java 9 and later keep their notices in the runtime's legal/ folder instead
            shutil.copyfile(home / name, notices / kept)
    (notices / "SOURCES.txt").write_text(
        f"nmrshiftdb2 predictor: unmodified AGPLv3, SVN revision {REVISION}: {BASE}/nmrshiftdb2\n"
        "Database: nmrshiftdb2 Database License (ODbL-derived; includes open-source-software condition), full license included.\n"
        "CDK dependencies: official nmrshiftdb2 SVN lib snapshot; CDK LGPL2.1, other embedded notices retained.\n"
        f"Java runtime: Eclipse Temurin {(java['runtime'] if isinstance(java['runtime'], tuple) else java.get('jre') if precompiled else java['jdk'])[0]} "
        "(GPLv2 with Classpath Exception; bundled notices retained).\n"
        "Local API bridge source: ShiftdbBridge.java in the shiftdb folder (AGPL-3.0, as the predictor it calls).\n"
        "No vendor source or predictor jar was modified.\n",
        encoding="utf-8")

    def pins(paths):
        return {path.relative_to(root).as_posix(): digest(path) for path in paths}

    runtime = folder / "jre"
    manifest = {"schema_version": 2, "database_revision": REVISION, "dependencies": DEPENDENCIES, "stereo": True,
                "timeout_seconds": 90,
                "asset_sha256": pins([*sorted(folder.glob("ShiftdbBridge*.class")), *[folder / name for name in PINNED]]),
                "java": (runtime / launcher).relative_to(root).as_posix(),
                "java_sha256": pins([runtime / launcher, runtime / machine, runtime / java["library"]])}
    temporary = root / "shiftdb.json.new"
    temporary.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    temporary.replace(root / "shiftdb.json")
    size = sum(path.stat().st_size for path in folder.rglob("*") if path.is_file())
    print(f"nmrshiftdb2 revision {REVISION} ready in {folder}: {size / 1e6:.0f} MB including the Java runtime.", flush=True)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, RuntimeError, subprocess.SubprocessError) as error:
        print(f"nmrshiftdb2 setup failed: {error}", file=sys.stderr)
        raise SystemExit(1)
