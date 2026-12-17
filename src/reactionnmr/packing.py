"""How an experiment's large files and records are kept on the disk: packed, without loss. No Qt, no store.

A saved experiment was 80 % two-dimensional spectra written as bare 64-bit numbers (45 experiments, 7.7 GB,
2026-12-14). A stored file (``pack`` / ``unpack``) is now written as blocks, each compressed by Zstandard after a byte
shuffle: the first bytes of all the block's numbers together, then the second bytes, and so on. A spectrometer's
whole-number data held in 64-bit floats then packs 3.4 to 5.4 times, floats with noise in their last bits 1.5 times;
plain zip gets 3.1 and 1.3 times and packs fifteen times slower. Every byte comes back as it was written: the store
still names a file by the SHA-256 of its unpacked contents and checks it on each read.

    b"SHPACK1\n"   8 bytes
    width          1 byte: bytes per number (the shuffle); 1 for a file that is not an array of numbers
    head           4 bytes, little-endian: length of the part kept as it is (an ``.npy`` file's header)
    size           8 bytes: length of the unpacked file, the head included
    block          4 bytes: unpacked bytes in each block but the last
    the head, then for each block: its packed length (4 bytes) and its Zstandard frame

Blocks keep the memory of a read at the file plus one block (a 537 MB map was read through 1.07 GB of copies before)
and let ``array`` fill the spectrum's own memory directly. A record's long JSON text (``pack_text``) is one Zstandard
frame, kept in the database as a BLOB where a short one stays TEXT.

Zstandard comes from ``imagecodecs``, which every install already has for Mnova files; imported at the first use
(14 ms), so that a window that opens no experiment does not load it.
"""

from __future__ import annotations

import io
import struct

import numpy as np

MAGIC = b"SHPACK1\n"
SUFFIX = ".shz"            # added to a packed file's name: it is no longer what its own extension says
BLOCK = 8 * 1024 * 1024
LEVEL = 3                  # Zstandard's: 300 MB/s packing; level 10 gained 2 % on spectra at a quarter of the speed
LEAST = 16 * 1024          # a smaller file is left as it is: it fills a few disk clusters either way
WORTH = .9                 # a file is kept packed only when that takes at most this share of its size
TEXT_LEAST = 4096          # a record's text shorter than this stays text
_FIXED = struct.Struct("<8sBIQI")
_BLOCK_MOST = 2 ** 30      # a larger block in a file's header is damage
_PACKED_ALREADY = frozenset({".npz", ".pdf", ".png", ".jpg", ".jpeg", ".zip", ".gz", ".xz", ".bz2", ".zst", ".7z"})


class PackingError(ValueError):
    """A packed file is damaged or was not written by ``pack``."""


def _codec():
    from imagecodecs import zstd_decode, zstd_encode
    return zstd_encode, zstd_decode


def _npy(contents) -> tuple[int, int, tuple | None]:
    """``(length of the header, bytes per number, (shape, fortran order, dtype))`` of an ``.npy`` file's first bytes;
    ``(0, 1, None)`` when they are not a header this module reads (then the file is packed as plain bytes)."""
    try:
        start = io.BytesIO(bytes(contents[:70_000]))
        version = np.lib.format.read_magic(start)
        read = {(1, 0): np.lib.format.read_array_header_1_0, (2, 0): np.lib.format.read_array_header_2_0}.get(version)
        if read is None:
            return 0, 1, None
        shape, fortran, dtype = read(start)
    except Exception:   # not an .npy file, or a header numpy refuses
        return 0, 1, None
    if dtype.hasobject or dtype.fields is not None or dtype.kind not in "biufc":
        return 0, 1, None
    width = dtype.itemsize // 2 if dtype.kind == "c" else dtype.itemsize
    return start.tell(), width, (shape, fortran, dtype)


def pack(contents: bytes, suffix: str = "") -> bytearray | None:
    """``contents`` packed, or None when the file is better kept as it is: small, of a kind that is compressed
    already (``.npz``, ``.pdf``), or not ``WORTH`` packing. ``suffix`` is the file's extension: an ``.npy`` array's
    numbers are shuffled by their width. Built in one growing buffer: joined from parts, a 537 MB map's packed file
    was held twice."""
    if len(contents) < LEAST or suffix.lower() in _PACKED_ALREADY:
        return None
    head, width = _npy(contents)[:2] if suffix.lower() == ".npy" else (0, 1)
    view = memoryview(contents)
    if (len(view) - head) % width:
        head, width = 0, 1
    encode = _codec()[0]
    block = BLOCK - BLOCK % width
    packed = bytearray(_FIXED.pack(MAGIC, width, head, len(view), block))
    packed += view[:head]
    limit = WORTH * len(view)
    for first in range(head, len(view), block):
        piece = view[first:first + block]
        if width > 1:
            piece = np.frombuffer(piece, np.uint8).reshape(-1, width).T.tobytes()
        frame = encode(piece, level=LEVEL)
        packed += struct.pack("<I", len(frame))
        packed += frame
        if len(packed) > limit:
            return None
    return packed


def is_packed(stored) -> bool:
    return bytes(stored[:len(MAGIC)]) == MAGIC


def unpacked_size(start) -> int:
    """The length of the unpacked file, read from a packed file's first ``_FIXED.size`` bytes."""
    try:
        magic, _width, _head, size, _block = _FIXED.unpack(bytes(start[:_FIXED.size]))
    except struct.error as error:
        raise PackingError("A packed file is cut short") from error
    if magic != MAGIC:
        raise PackingError("Not a packed file")
    return size


def measured(file) -> int:
    """The unpacked length of the packed file open as ``file``, after a check that its blocks end where the file
    ends. Only each block's length is read, so a file cut short is found without unpacking it."""
    start = file.read(_FIXED.size)
    size = unpacked_size(start)
    _magic, _width, head, _size, block = _FIXED.unpack(start)
    if not 0 < block <= _BLOCK_MOST or head > size:
        raise PackingError("A packed file's header is damaged")
    end = file.seek(0, io.SEEK_END)
    count, at = 0, _FIXED.size + head
    while at < end:
        file.seek(at)
        length = file.read(4)
        if len(length) < 4:
            raise PackingError("A packed file is cut short")
        at += 4 + struct.unpack("<I", length)[0]
        count += 1
    if at != end or count != -(-(size - head) // block):
        raise PackingError("A packed file's blocks do not fill the size its header gives")
    return size


def open_packed(stored) -> tuple[bytes, bytearray]:
    """``(head, rest)`` of the file ``pack`` packed: the part kept as it was and everything after it, unpacked into one
    writable buffer. ``PackingError`` when the file is damaged."""
    view = memoryview(stored)
    size = unpacked_size(view)
    _magic, width, head, _size, block = _FIXED.unpack(bytes(view[:_FIXED.size]))
    place = _FIXED.size + head
    if width < 1 or not 0 < block <= _BLOCK_MOST or block % width or head > size or (size - head) % width or place > len(view):
        raise PackingError("A packed file's header is damaged")
    count, at = 0, place   # the blocks are counted before any memory is taken: a damaged size must not ask for it
    while at < len(view):
        if at + 4 > len(view):
            raise PackingError("A packed file is cut short")
        at += 4 + struct.unpack_from("<I", view, at)[0]
        count += 1
    if at != len(view) or count != -(-(size - head) // block):
        raise PackingError("A packed file's blocks do not fill the size its header gives")
    decode = _codec()[1]
    try:
        rest = bytearray(size - head)
        out = np.frombuffer(rest, np.uint8) if rest else None
        for first in range(0, len(rest), block):
            length = struct.unpack_from("<I", view, place)[0]
            piece = decode(view[place + 4:place + 4 + length])
            place += 4 + length
            last = min(first + block, len(rest))
            if len(piece) != last - first:
                raise PackingError("A packed block has another length than its header says")
            if width > 1:
                out[first:last].reshape(-1, width)[:] = np.frombuffer(piece, np.uint8).reshape(width, -1).T
            else:
                rest[first:last] = piece
    except PackingError:
        raise
    except Exception as error:   # the codec's own error types, or no memory for what a damaged block claims
        raise PackingError(f"A packed file is damaged ({type(error).__name__})") from error
    return bytes(view[_FIXED.size:_FIXED.size + head]), rest


def unpack(stored) -> bytes:
    """The file ``pack`` packed, as it was."""
    head, rest = open_packed(stored)
    return head + rest


def array(head: bytes, rest: bytearray) -> np.ndarray | None:
    """The array of an unpacked ``.npy`` file whose header is ``head`` and whose numbers are ``rest``
    (``open_packed``), sharing ``rest``'s memory: no second copy of a spectrum. None when ``head`` is not such a
    header; the caller then reads the whole file with numpy."""
    length, _width, described = _npy(head)
    if described is None or length != len(head):
        return None
    shape, fortran, dtype = described
    if int(np.prod(shape, dtype=np.int64)) * dtype.itemsize != len(rest):
        return None
    return np.frombuffer(rest, dtype).reshape(shape, order="F" if fortran else "C")


def pack_text(text: str) -> str | bytes:
    """A record's JSON text as the database keeps it: itself when short, else one Zstandard frame (bytes)."""
    if len(text) < TEXT_LEAST:
        return text
    return bytes(_codec()[0](text.encode("utf-8"), level=LEVEL))


def unpack_text(kept) -> str:
    """The text ``pack_text`` kept."""
    if isinstance(kept, str):
        return kept
    try:
        return bytes(_codec()[1](bytes(kept))).decode("utf-8")
    except Exception as error:
        raise PackingError(f"A record's packed text is damaged ({type(error).__name__})") from error
