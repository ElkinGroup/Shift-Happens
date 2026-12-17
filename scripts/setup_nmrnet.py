"""Fetch the pinned NMRNet model code and solution-state H/C weights into the prediction folder.

Runs on any platform with the standard library alone. Only the 21 source files prediction loads are taken
from NMRNet and Uni-Core, each checked against a pinned hash; the package ``__init__`` files that import
training-only packages are left out, so the model needs PyTorch, NumPy and RDKit and nothing else. Only two
fine-tuned fold-0 checkpoints (about 920 MB compressed) and the model dictionary are range-extracted from
the author archive; the 38 GB collection is never downloaded in full. Where PyTorch is installed (both kits run this
with the program's own Python, which has it), each checkpoint is then kept as ``<H|C>-model.pt``: its ``args`` and
``model`` alone, the two entries the worker loads, without the optimizer state that is two thirds of its bytes (190
of 571 MB; every tensor identical). The result is what the application and the installer carry: ``nmrnet/`` and
``nmrnet.json``.
"""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
import struct
import sys
import time
import urllib.error
import urllib.request
import zlib

try:        # check certificates as the computer itself does: Python's own check fails on some machines (an expired
    import truststore    # path in SourceForge's new Let's Encrypt chain) where the system's check passes
    truststore.inject_into_ssl()
except ImportError:
    pass


SOURCE_REVISION = "454c34fdf76454afd4a15bd590b09155eaf0811a"
UNICORE_REVISION = "ace6fae1c8479a9751f2bb1e1d6e4047427bc134"
RAW = {"uninmr": f"https://raw.githubusercontent.com/Colin-Jay/NMRNet/{SOURCE_REVISION}/",
       "unicore": f"https://raw.githubusercontent.com/dptech-corp/Uni-Core/{UNICORE_REVISION}/"}
# SHA-256 of each file with LF line endings, as it is in the pinned revision.
SOURCE_SHA256 = {
    "unicore/data/dictionary.py": "3c27d24d618473cd4dafa70703941419ef1ee2155ad819bc2c8e83e942003223",
    "unicore/distributed/__init__.py": "13d41b2def720b6a782f417587490895681052effb86841e3bf78314d26d161d",
    "unicore/distributed/legacy_distributed_data_parallel.py": "cb7de256ce09534c39caae635730112cc2398cdfeb3870e39d6edfdf37531070",
    "unicore/distributed/module_proxy_wrapper.py": "10c52655e476db51b355ad56cc7b63a0b55a6d73924267dda4dca8e3977e65af",
    "unicore/distributed/utils.py": "cd55df3cafedc67edbb3a389c5cc136b07caba33d4cf73bae8b61e64ae0414e7",
    "unicore/models/__init__.py": "141c06429f839137f4cfa5bfb7875bc9432b6dcd10e80cdf0ae89853459ae5d1",
    "unicore/models/distributed_unicore_model.py": "b0d5fdb0212359bf4a2116f297a84d8c3c713197e846f34cef0f87c37ad7ca38",
    "unicore/models/unicore_model.py": "811f5faf1df00d2970e8b1fd7639f3bb7478313cc101f8624a7e6f0d274f15c5",
    "unicore/modules/__init__.py": "92b6907914abfd33ac745f828b2ed826d65a49092a10c42a31117ab1a708d266",
    "unicore/modules/layer_norm.py": "49f02e63a8b2a32c77aa1c867b226701f8f21fc69c8ac8313ae0437d9d526462",
    "unicore/modules/multihead_attention.py": "6db4573e32dc3e6febda78d3c37ed576d409b15ddc4163104ca91d6e125c87e8",
    "unicore/modules/rms_norm.py": "0b1c219d2dab2b8d8f6ab40689811eb29b7a19212570231e98280784b758c93f",
    "unicore/modules/softmax_dropout.py": "9c133f7554ae63a624284093d6379214d3a3c368f0166599649c2e3b40a34dcb",
    "unicore/modules/transformer_decoder.py": "9820092253fb503aeca525190ab6db69a35fdd4756c990076b587c98b7e7aa2a",
    "unicore/modules/transformer_decoder_layer.py": "ead9e529a88ed3f0ac656906e8c8d50888af684e146172e16a0523161252cdab",
    "unicore/modules/transformer_encoder.py": "170f0eb066927e1bfd772634743b934a753efeca11e4b174ec22905fa9b81e69",
    "unicore/modules/transformer_encoder_layer.py": "d052d7f87f8615ac7a92f24e6ced6b6a44b500a03bd6d2b3b8be7845575ce93f",
    "unicore/utils.py": "5e4710ef77a06c2b7968d5b54436794563a4fb37a21312d1c7fba81b2ae2f5a1",
    "uninmr/models/__init__.py": "dd7f2952df25c9b7d8cad0c4ee3b71aed265a5a49bf92496dd93ae0b21b8dfe0",
    "uninmr/models/transformer_encoder_with_pair.py": "a58779aabfda40180b9bf15995ec6cbc25dfed0a3876ce35c857304960b26529",
    "uninmr/models/unimat.py": "fd9fe1fe650ccbb8a98dd00a31a63fd2f0fcfecece9895bba4a4b33e192fba68",
}
LICENSE_SHA256 = {"uninmr": "e7d45bd85ac1424c5d429840f2ce4252997409751a6b7a229e14a3781d6ee556",
                  "unicore": "451088b58f44fae30a620a7d6cec1cf0ffe570328920743951946eef0c31309f"}
WEIGHTS_RECORD = "19142375"
ARCHIVE_URL = f"https://zenodo.org/api/records/{WEIGHTS_RECORD}/files/weights.zip/content"
ARCHIVE_SIZE = 37935662387
TASKS = {
    "1H": "H_mol_pre_all_h_220816_global_0_kener_gauss_atomdes_0_unimol_large_atom_regloss_mae_lr_5e-3_bs_16_0.06_400",
    "13C": "C_mol_pre_all_h_220816_global_0_kener_gauss_atomdes_0_unimol_large_atom_regloss_mae_lr_1e-3_bs_16_0.06_200",
}
KNOWN_HASHES = {
    "mol_dict.txt": "94135cb9a9198f988de684cb61e2c372882a3bd59b8320effbae704c38057127",
    "H-checkpoint_best.pt": "bb25d02a103a63c54cb4dbd0a010bf5425ffb3c15ba8209cc38bab12f0a2341f",
    "C-checkpoint_best.pt": "0efb06c233a6e851629f695e516d94209963fb60df39194a5dbb20bd3cb9db7b",
}
# The model-only files (``model_only``: args and model of the pinned checkpoints above, as torch 2.15.0 saves them),
# also published as assets of release MODELS_TAG of the repository of updates (read with a token only if one is given):
# they are fetched from there, 381 MB instead of the 920 MB of compressed checkpoints from Zenodo, which stays the
# route when the release cannot be reached or when a file differs from its pin. CC BY 4.0 allows
# passing on the changed weights with their credit (licenses/SOURCES.txt).
MODEL_ONLY_SHA256 = {"H-model.pt": "4fa578d02a5600ef5c841490710ff56ae97027bb2c162f5d71bcb7de5f6c7d50",
                     "C-model.pt": "1201890b0c87e31d340ace8d13a4817bf6cc0e95fa7819f25d335d975a25c620"}
WAITS = (0, 2, 5, 15, 30)    # seconds before each try
DEFAULT_REPOSITORY = "ElkinGroup/Shift-Happens"
RELEASES = f"https://api.github.com/repos/{DEFAULT_REPOSITORY}/releases"
MODELS_TAG = "models-nmrnet-1"
RELEASE_SHA256 = {**MODEL_ONLY_SHA256, "mol_dict.txt": KNOWN_HASHES["mol_dict.txt"]}     # the release's assets
# Mean and scale of the released target scalers (target_scaler.ss, SHA-256 8a577ddc... for H and f6678369... for C),
# read on 2026-10-05 with scikit-learn and checked for exact float32 agreement with its inverse_transform.
SCALERS = {"1H": {"mean": 35.670242549232775, "scale": 53.664124689839866},
           "13C": {"mean": 82.59779992522421, "scale": 57.81721625691545}}


def digest(path):
    value = sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            value.update(chunk)
    return value.hexdigest()


def fetch_source(url, target, expected):
    """Download one text file, or accept the copy already there, when its LF form has the pinned hash."""
    if target.is_file() and sha256(target.read_bytes()).hexdigest() == expected:
        return
    with urllib.request.urlopen(url, timeout=90) as response:
        content = response.read(2_000_000).replace(b"\r\n", b"\n")
    if sha256(content).hexdigest() != expected:
        raise RuntimeError("A model source file differs from its pinned revision: " + target.name)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(content)


def range_read(start, end):
    request = urllib.request.Request(ARCHIVE_URL, headers={"Range": f"bytes={start}-{end}",
        "User-Agent": "ShiftHappens-local-model-setup/1"})
    for attempt, wait in enumerate(WAITS):
        time.sleep(wait)
        try:
            with urllib.request.urlopen(request, timeout=45) as response:
                expected = f"bytes {start}-{end}/{ARCHIVE_SIZE}"
                if response.status != 206 or response.headers.get("Content-Range") != expected:
                    raise RuntimeError("The public archive did not honor its bounded byte range; download stopped.")
                content = response.read(end-start+2)
                if len(content) != end-start+1:
                    raise OSError("The archive returned an incomplete byte range.")
                return content
        except (TimeoutError, OSError, urllib.error.URLError):
            if attempt == len(WAITS) - 1:
                raise
            print("Retrying a bounded checkpoint download chunk", flush=True)
    raise RuntimeError("Checkpoint download could not complete.")


def zip_inventory():
    tail = range_read(ARCHIVE_SIZE-65536, ARCHIVE_SIZE-1)
    offset = tail.rfind(b"PK\x05\x06")
    if offset < 20:
        raise RuntimeError("The released archive has no valid ZIP directory.")
    end = struct.unpack_from("<4s4H2LH", tail, offset)
    length, location = end[5], end[6]
    if location == 0xffffffff:
        locator = struct.unpack_from("<4sLQL", tail, offset-20)
        ext = struct.unpack("<4sQ2H2L4Q", range_read(locator[2], locator[2]+55))
        length, location = ext[-2:]
    if length > 2_000_000:
        raise RuntimeError("The archive directory exceeds the setup limit.")
    content = range_read(location, location+length-1)
    files = {}
    cursor = 0
    while cursor < len(content):
        row = struct.unpack_from("<4s6H3L5H2L", content, cursor)
        if row[0] != b"PK\x01\x02":
            raise RuntimeError("Invalid archive directory entry.")
        n, e, c = row[10:13]
        name = content[cursor+46:cursor+46+n].decode("utf-8")
        extra = content[cursor+46+n:cursor+46+n+e]
        position = row[-1]
        if position == 0xffffffff:
            extra_cursor = 0
            while extra_cursor < len(extra):
                tag, size = struct.unpack_from("<HH", extra, extra_cursor)
                data = extra[extra_cursor+4:extra_cursor+4+size]
                extra_cursor += 4+size
                if tag == 1:
                    skip = 8*(row[9] == 0xffffffff)+8*(row[8] == 0xffffffff)
                    position = struct.unpack_from("<Q", data, skip)[0]
                    break
        files[name] = {"offset": position, "method": row[4], "crc32": row[7],
                       "compressed": row[8], "uncompressed": row[9]}
        cursor += 46+n+e+c
    return files


def fetch_entry(entry, target, scratch):
    if target.exists() and digest(target) == KNOWN_HASHES[target.name]:
        return
    if entry["method"] not in (0, 8) or entry["compressed"] > 600_000_000 or entry["uncompressed"] > 700_000_000:
        raise RuntimeError("The selected checkpoint has unexpected dimensions or compression.")
    header = struct.unpack("<4s5H3L2H", range_read(entry["offset"], entry["offset"]+29))
    start = entry["offset"]+30+header[-2]+header[-1]
    scratch.mkdir(parents=True, exist_ok=True)
    compressed = scratch / (target.name + ".compressed-download")
    offset = compressed.stat().st_size if compressed.exists() else 0
    if offset > entry["compressed"]:
        raise RuntimeError("Unexpected partial download size; delete " + str(compressed))
    with compressed.open("ab") as handle:
        while offset < entry["compressed"]:
            count = min(8*1024*1024, entry["compressed"]-offset)
            block = range_read(start+offset, start+offset+count-1)
            handle.write(block)
            handle.flush()
            offset += count
            print(f"{target.name}: {offset/entry['compressed']:.0%} downloaded", flush=True)
    decoder = zlib.decompressobj(-15) if entry["method"] == 8 else None
    partial = scratch / (target.name + ".verified-partial")
    crc = size = 0
    with compressed.open("rb") as source, partial.open("wb") as output:
        for chunk in iter(lambda: source.read(1024*1024), b""):
            chunk = decoder.decompress(chunk) if decoder else chunk
            crc = zlib.crc32(chunk, crc)
            size += len(chunk)
            output.write(chunk)
        if decoder:
            chunk = decoder.flush()
            crc = zlib.crc32(chunk, crc)
            size += len(chunk)
            output.write(chunk)
    if size != entry["uncompressed"] or crc != entry["crc32"]:
        raise RuntimeError("Extracted checkpoint failed the author archive CRC/size check.")
    if digest(partial) != KNOWN_HASHES[target.name]:
        raise RuntimeError("Extracted checkpoint failed its pinned checksum.")
    shutil.move(partial, target)
    compressed.unlink()


def _github(url, token, accept, start=0):
    """A GitHub API reply; the token goes in an unredirected header, so an asset's redirect to a signed download on
    another host does not carry it, while the byte range does."""
    request = urllib.request.Request(url, headers={"Accept": accept, "User-Agent": "ShiftHappens-local-model-setup/1",
                                                   "X-GitHub-Api-Version": "2022-11-28",
                                                   **({"Range": f"bytes={start}-"} if start else {})})
    request.add_unredirected_header("Authorization", f"Bearer {token}")
    return urllib.request.urlopen(request, timeout=60)


def fetch_release_models(token, targets, scratch):
    """Fetch the model-only files from release MODELS_TAG into ``targets`` ({name: path}); a broken transfer goes on
    from where it stopped, at the next try or the next run. False (and one line why) when any is not fetched; the
    files that were are kept."""
    try:
        with _github(f"{RELEASES}/tags/{MODELS_TAG}", token, "application/vnd.github+json") as reply:
            listed = json.loads(reply.read(1 << 20))["assets"]
        assets = {asset["name"]: asset["url"] for asset in listed}
        sizes = {asset["name"]: asset["size"] for asset in listed}
        scratch.mkdir(parents=True, exist_ok=True)
        for name, target in targets.items():
            if not assets.get(name, "").startswith(f"{RELEASES}/assets/"):
                raise RuntimeError(f"the release has no {name}")
            partial = scratch / (name + ".release-download")
            for attempt, wait in enumerate(WAITS):
                time.sleep(wait)
                start = partial.stat().st_size if partial.exists() else 0
                if start == sizes[name]:
                    break
                try:
                    with _github(assets[name], token, "application/octet-stream", start) as reply:
                        resumed = start and reply.status == 206
                        with partial.open("ab" if resumed else "wb") as stream:
                            while block := reply.read(8 * 1024 * 1024):
                                stream.write(block)
                                print(f"{name}: {stream.tell() / 1e6:.0f} MB downloaded", flush=True)
                            if stream.tell() < sizes[name]:
                                raise ConnectionError("the transfer ended early")
                    break
                except (TimeoutError, OSError) as error:
                    if attempt == len(WAITS) - 1:
                        raise
                    print(f"Retrying {name} from {partial.stat().st_size / 1e6:.0f} MB ({type(error).__name__})", flush=True)
            if digest(partial) != RELEASE_SHA256[name]:
                partial.unlink()
                raise RuntimeError(f"{name} from the release differs from its pinned checksum")
            shutil.move(partial, target)
        return True
    except (OSError, RuntimeError, ValueError, KeyError) as error:
        print(f"The trimmed NMRNet models were not fetched from the release ({error}); fetching them from Zenodo.",
              flush=True)
        return False


def fetch_public_release_models(repository, targets, scratch):
    """Fetch the trimmed model-only files directly from a public GitHub Release (no token, no API rate limit)."""
    try:
        base = f"https://github.com/{repository}/releases/download/{MODELS_TAG}"
        scratch.mkdir(parents=True, exist_ok=True)
        for name, target in targets.items():
            partial = scratch / (name + ".release-download")
            url = f"{base}/{name}"
            for attempt, wait in enumerate(WAITS):
                time.sleep(wait)
                start = partial.stat().st_size if partial.exists() else 0
                request = urllib.request.Request(url, headers={"User-Agent": "ShiftHappens-local-model-setup/1",
                                                               **({"Range": f"bytes={start}-"} if start else {})})
                try:
                    with urllib.request.urlopen(request, timeout=60) as reply:
                        resumed = start and reply.status == 206
                        length = reply.headers.get("Content-Length")
                        with partial.open("ab" if resumed else "wb") as stream:
                            end = stream.tell() + int(length) if length else None
                            while block := reply.read(8 * 1024 * 1024):
                                stream.write(block)
                                print(f"{name}: {stream.tell() / 1e6:.0f} MB downloaded", flush=True)
                            if end is not None and stream.tell() < end:
                                raise ConnectionError("the transfer ended early")
                    break
                except urllib.error.HTTPError as error:
                    if error.code == 416:
                        partial.unlink(missing_ok=True)
                    elif error.code in (401, 403, 404, 410):
                        raise
                except (TimeoutError, OSError) as error:
                    if attempt == len(WAITS) - 1:
                        raise
                    print(f"Retrying {name} from {partial.stat().st_size / 1e6:.0f} MB ({type(error).__name__})", flush=True)
            if digest(partial) != RELEASE_SHA256[name]:
                partial.unlink()
                raise RuntimeError(f"{name} from the release differs from its pinned checksum")
            shutil.move(partial, target)
        return True
    except (OSError, RuntimeError, ValueError, KeyError) as error:
        print(f"The trimmed NMRNet models were not fetched from the public release ({error}); fetching them from Zenodo.",
              flush=True)
        return False


def model_only(checkpoint, target):
    """Write ``target``: ``checkpoint``'s ``args`` and ``model``, without its optimizer state; False when PyTorch is
    not installed here (the full checkpoint is kept and used then)."""
    try:
        import torch
    except ImportError:
        return False
    full = torch.load(checkpoint, map_location="cpu", weights_only=False)
    temporary = target.with_name(target.name + ".new")
    torch.save({"args": full["args"], "model": full["model"]}, temporary)
    temporary.replace(target)
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parent.parent / ".local" / "prediction")
    parser.add_argument("--token-file", type=Path, help="optional read-only token for a private repository of updates")
    parser.add_argument("--repository", default=os.environ.get("SHIFT_HAPPENS_RELEASE_REPO") or DEFAULT_REPOSITORY,
                        help="GitHub OWNER/REPO hosting the models-nmrnet-1 release")
    options = parser.parse_args()
    root = options.root.resolve()
    try:
        token = options.token_file.read_text(encoding="utf-8").strip() if options.token_file else ""
    except OSError:
        token = ""
    folder, scratch = root / "nmrnet", root.parent / "prediction-downloads"
    folder.mkdir(parents=True, exist_ok=True)
    for name, expected in SOURCE_SHA256.items():
        fetch_source(RAW[name.split("/")[0]] + name, folder / name, expected)
    for package, expected in LICENSE_SHA256.items():
        fetch_source(RAW[package] + "LICENSE", folder / "licenses" / f"{package}-LICENSE.txt", expected)
    try:
        previous = json.loads((root / "nmrnet.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        previous = {}
    made = previous.get("model_only_from") or {}

    def kept(path, original):
        """A model-only file with its pin, or one this script made from the pinned ``original`` (with another
        PyTorch, whose bytes may differ) and that is unchanged since."""
        if not path.is_file():
            return False
        relative, found = path.relative_to(root).as_posix(), digest(path)
        return found == MODEL_ONLY_SHA256[path.name] or (
            made.get(relative) == KNOWN_HASHES[original] and found == (previous.get("asset_sha256") or {}).get(relative))
    small = {nucleus: folder / (nucleus[-1] + "-model.pt") for nucleus in TASKS}
    sources = {nucleus: folder / (nucleus[-1] + "-checkpoint_best.pt") for nucleus in TASKS}
    dictionary = folder / "mol_dict.txt"
    wanted = {path.name: path for nucleus, path in small.items() if not kept(path, sources[nucleus].name)}
    if not (dictionary.is_file() and digest(dictionary) == KNOWN_HASHES[dictionary.name]):
        wanted[dictionary.name] = dictionary
    if wanted:
        if token:
            fetch_release_models(token, wanted, scratch)
        else:
            fetch_public_release_models(options.repository, wanted, scratch)
    selected = {"weights/finetune/liquid/mol_dict.txt": dictionary}
    models = {}
    for nucleus, name in TASKS.items():
        if not kept(small[nucleus], sources[nucleus].name):
            selected[f"weights/finetune/liquid/{name}/cv_seed_42_fold_0/checkpoint_best.pt"] = sources[nucleus]
    if not all(target.exists() and digest(target) == KNOWN_HASHES[target.name] for target in selected.values()):
        inventory = zip_inventory()
        for name, target in selected.items():
            if name not in inventory:
                raise RuntimeError("The pinned author checkpoint is absent from the archive.")
            fetch_entry(inventory[name], target, scratch)
    used, model_only_from, replaced = [folder / "mol_dict.txt"], {}, []
    for nucleus in TASKS:
        model, checkpoint = small[nucleus], sources[nucleus]
        if kept(model, checkpoint.name) or model_only(checkpoint, model):
            replaced.append(checkpoint)       # removed once the manifest names the model-only file
            chosen = model
            model_only_from[model.relative_to(root).as_posix()] = KNOWN_HASHES[checkpoint.name]
        else:
            chosen = checkpoint
        used.append(chosen)
        models[nucleus] = {"checkpoint": chosen.relative_to(root).as_posix(), "scaler": SCALERS[nucleus]}
    assets = [*(folder / name for name in SOURCE_SHA256), *used]
    manifest = {"schema_version": 2, "source_revision": SOURCE_REVISION, "unicore_source_revision": UNICORE_REVISION,
                "weights_record": WEIGHTS_RECORD, "weights_license": "CC-BY-4.0", "source_license": "MIT",
                "models": models, "model_only_from": model_only_from,
                "dictionary": (folder / "mol_dict.txt").relative_to(root).as_posix(),
                "device": "cpu", "threads": 4, "seed": 2026, "max_steps": 2000, "timeout_seconds": 180,
                "asset_sha256": {path.relative_to(root).as_posix(): digest(path) for path in assets}}
    (folder / "licenses" / "SOURCES.txt").write_text(
        f"NMRNet model code: https://github.com/Colin-Jay/NMRNet revision {SOURCE_REVISION} (MIT).\n"
        f"Uni-Core model code: https://github.com/dptech-corp/Uni-Core revision {UNICORE_REVISION} (MIT).\n"
        f"Weights: https://zenodo.org/records/{WEIGHTS_RECORD} (CC BY 4.0), liquid H and C, cross-validation fold 0;\n"
        "changed: each checkpoint is kept without its optimizer state (its args and model weights unchanged).\n"
        "Citation: Xu et al., Nature Computational Science 5, 292-300 (2025), DOI:10.1038/s43588-025-00783-z\n"
        "Accuracy for B-containing and B + Si chemistry is not established.\n", encoding="utf-8")
    temporary = root / "nmrnet.json.new"
    temporary.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    temporary.replace(root / "nmrnet.json")
    for checkpoint in replaced:
        checkpoint.unlink(missing_ok=True)
    size = sum(path.stat().st_size for path in assets)
    print(f"NMRNet ready in {folder}: {len(assets)} files, {size / 1e6:.0f} MB.", flush=True)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, RuntimeError, urllib.error.URLError, struct.error) as error:
        print(f"NMRNet setup failed: {error}", file=sys.stderr)
        raise SystemExit(1)
