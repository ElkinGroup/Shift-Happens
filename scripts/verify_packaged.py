"""Read files, before they are handed on, for what must stay on the computer that made them: an API key or GitHub
token (allowed only as a kit's own ``update-token``), this computer's folders or name, a worktree or the Dropbox
folder, a settings, library or experiment file of the app, a labmate's sample code
(``packaging/private-names.txt``) and any word given with ``--forbid``. A zip archive or wheel is read whole except
its members' compressed data, which is read uncompressed through each member instead (archives inside archives the
same way); a member that cannot be read is a find.

Both kit builders run it on every kit they write and delete a kit with a find (``make_delivery.refuse_private``); the
public-release builder runs it on its tree.

Usage: python scripts/verify_packaged.py --scan PATH... [--forbid WORD...]
"""
from __future__ import annotations

import argparse
import io
import json
import os
from pathlib import Path
import re
import zipfile

PRIVATE_NAMES = Path(__file__).resolve().parents[1] / "packaging" / "private-names.txt"
API_KEY = re.compile(rb"sk-ant-[A-Za-z0-9_\-]{24,}")
GITHUB_TOKEN = re.compile(rb"(?:github_pat_|gh[pousr]_)[A-Za-z0-9_]{20,}")
TOKEN_MEMBER = "update-token"     # a kit's one place for the update token (make_delivery.update_token)


def token_allowed(where: str) -> bool:
    """Whether a GitHub token may be at ``where``: only a kit's own ``update-token``, a member one folder inside a zip
    (``kit.zip!ShiftHappens-.../update-token``) or, in the Mac kit, in its installer app's resources
    (``kit.zip!ShiftHappens-.../installer/Install Shift Happens.app/Contents/Resources/update-token``); never in its wheel, a
    loose file or a tracked one."""
    parts = where.split("!")
    if len(parts) != 2 or not parts[0].lower().endswith(".zip") or "/" not in parts[1]:
        return False
    inside = parts[1].split("/", 1)[-1]
    return inside in (TOKEN_MEMBER, f"installer/Install Shift Happens.app/Contents/Resources/{TOKEN_MEMBER}")


def private_names():
    """The labmates' sample codes and folders (``packaging/private-names.txt``) as one pattern over bytes; None in a
    public copy of the source, which does not carry the list (it names the samples)."""
    if not PRIVATE_NAMES.is_file():
        return None
    lines = [line.strip() for line in PRIVATE_NAMES.read_text(encoding="utf-8").splitlines()
             if line.strip() and not line.startswith("#")]
    return re.compile(rb"(?<![a-z0-9])(?:" + b"|".join(line.encode() for line in lines) + rb")(?![a-z0-9])", re.I)


ARCHIVES = (".zip", ".whl")


def _outside_members(data, archive):
    """The archive's bytes with each member's stored (compressed) data replaced by one newline: everything else stays,
    the bytes before the archive, local and central headers with their names, extra fields and comments, gaps between
    members and anything after the end. Compressed data is close to random, so a short name pattern matches it by
    chance (a kit failed on a sample code found in no member, 2026-11-23); what it holds is read uncompressed through
    the members instead."""
    kept, at = [], 0
    for info in sorted(archive.infolist(), key=lambda info: info.header_offset):
        header = data[info.header_offset:info.header_offset + 30]
        if len(header) < 30 or header[:4] != b"PK\x03\x04":
            continue           # a header where none should be: its bytes stay in what is read
        start = (info.header_offset + 30 + int.from_bytes(header[26:28], "little")
                 + int.from_bytes(header[28:30], "little"))
        if start < at:
            continue
        kept += [data[at:start], b"\n"]
        at = start + info.compress_size
    kept.append(data[at:])
    return b"".join(kept)


def _members(archive, place):
    """``(where, bytes)`` of every member of a zip archive, by its path (``archive!member``), read uncompressed; an
    archive inside it (a wheel inside a kit, an example inside the wheel) gives its bytes outside its members' data
    and then its own members. A member that cannot be read (encrypted, damaged, compressed some unknown way) gives
    ``None``."""
    for member in archive.infolist():
        if member.is_dir():
            continue
        where = f"{place}!{member.filename}"
        try:
            data = archive.read(member)
        except Exception:      # whatever zipfile raises for it, the member stays unread, which is a find
            yield where, None
            continue
        if member.filename.lower().endswith(ARCHIVES) and zipfile.is_zipfile(io.BytesIO(data)):
            with zipfile.ZipFile(io.BytesIO(data)) as inner:
                yield where, _outside_members(data, inner)
                yield from _members(inner, where)
        else:
            yield where, data


def _contents(path, place):
    """``(where, bytes)`` blocks of one file. A zip archive or wheel gives its bytes outside its members' compressed data,
    then each member uncompressed (``_members``); any other file is read as it is."""
    if path.suffix.lower() in ARCHIVES and zipfile.is_zipfile(path):
        data = path.read_bytes()
        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            yield place, _outside_members(data, archive)
            yield from _members(archive, place)
        return
    with path.open("rb") as stream:
        while block := stream.read(8 * 1024 * 1024):
            yield place, block


def private(roots, forbid=()):
    """Read every file under ``roots`` (folders or files) for what must not ship or be uploaded; raise on a find.

    An Anthropic API key or a GitHub token by its form (a token only in a kit's ``update-token``); this computer's
    user folder and name, a worktree or the Dropbox folder of the build computer (a path of the build, such as a link Chrome
    made absolute when printing a page to PDF); a settings, library or experiment file of the app; a labmate's sample code or folder (``packaging/private-names.txt``); and
    each word of ``forbid``. File names and contents, without regard to case. A zip archive or wheel is read whole except
    the byte ranges that hold its members' compressed data, and each member is read by its name and uncompressed
    contents, archives inside it the same way; a member that cannot be read is a find.
    """
    home = str(Path.home()).lower()
    needles = {"this user's folder": [home.encode(), home.replace("\\", "/").encode(), home.replace("\\", "\\\\").encode()],
               "this computer's name": [os.environ.get("COMPUTERNAME", "").lower().encode()],
               # written in two parts, so that this file does not find itself
               "a worktree of the build computer": [b"/wt" + b"-sh-", b"\\wt" + b"-sh-"], "the Dropbox folder": [b"mit " + b"dropbox"]}
    needles.update({f'the word "{word}"': [word.lower().encode()] for word in forbid})
    names = private_names()
    found, count = set(), 0
    for root in map(Path, roots):
        for path in sorted(root.rglob("*")) if root.is_dir() else [root]:
            if not path.is_file():
                continue
            count += 1
            relative = path.relative_to(root).as_posix() if root.is_dir() else path.name
            if path.name.lower() in ("shift happens.ini", "library.json") or ".rnmr/" in relative.lower() + "/":
                found.add((relative, "a settings, library or experiment file"))
            found.update((relative, f'the word "{word}" in its name') for word in forbid if word.lower() in relative.lower())
            if names and names.search(relative.encode()):
                found.add((relative, "a labmate's sample in its name"))
            kept = {}
            for where, block in _contents(path, relative):
                if where != relative and where not in kept:     # an archive's member: its name, as for a file's
                    member = where.rsplit("!", 1)[1]
                    if member.rsplit("/", 1)[-1].lower() in ("shift happens.ini", "library.json"):
                        found.add((where, "a settings or library file"))
                    found.update((where, f'the word "{word}" in its name') for word in forbid if word.lower() in member.lower())
                    if names and names.search(member.encode()):
                        found.add((where, "a labmate's sample in its name"))
                if block is None:
                    found.add((where, "a member that could not be read"))
                    continue
                block = kept.get(where, b"") + block
                lowered = block.lower()
                if API_KEY.search(block):
                    found.add((where, "an API key"))
                if GITHUB_TOKEN.search(block) and not token_allowed(where):
                    found.add((where, "a GitHub token"))
                if names and (match := names.search(block)):
                    found.add((where, f'a labmate\'s sample: "{match.group().decode("latin-1")}"'))
                found.update((where, what) for what, group in needles.items()
                             if any(needle and needle in lowered for needle in group))
                kept[where] = block[-200:]
    assert not found, sorted(found)
    return {"files_read": count, "words": len(forbid), "found": []}


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--scan", nargs="+", type=Path, metavar="PATH", required=True, help="files or folders to read")
    parser.add_argument("--forbid", nargs="*", default=[], metavar="WORD",
                        help="words that must appear nowhere, in a file's name or contents")
    args = parser.parse_args()
    print(json.dumps(private(args.scan, args.forbid)))


if __name__ == "__main__":
    main()
