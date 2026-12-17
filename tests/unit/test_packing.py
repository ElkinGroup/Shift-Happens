"""Stored files and record text are packed without loss: every byte comes back as it was written."""
import io
import json

import numpy as np
import pytest

from reactionnmr import packing

RANDOM = np.random.default_rng(7)


def saved(array, **options) -> bytes:
    out = io.BytesIO()
    np.save(out, array, allow_pickle=False, **options)
    return out.getvalue()


def odd_values():
    """Floats whose bits a careless round trip changes: NaNs with a payload, both zeros, the infinities, subnormals."""
    bits = np.array([0x7FF8000000000001, 0xFFF0000000000000, 0x7FF0000000000000, 0x8000000000000000, 0, 1, 0x7FF4000000000BAD],
                    dtype=np.uint64)
    return np.tile(bits, 4096).view(np.float64)


ARRAYS = {
    "a spectrometer's whole numbers in float64": np.round(RANDOM.normal(0, 5000, (64, 2048))),
    "float64 with a smooth signal": np.cumsum(np.round(RANDOM.normal(0, 3, 60_000))) / 8,
    "float32": np.round(RANDOM.normal(0, 900, (300, 257))).astype(np.float32),
    "int32": RANDOM.integers(-40_000, 40_000, 50_000, dtype=np.int32),
    "int16": RANDOM.integers(-300, 300, (7, 11, 301), dtype=np.int16),
    "complex128": np.round(RANDOM.normal(0, 700, 30_000)) + 1j * np.round(RANDOM.normal(0, 700, 30_000)),
    "an array kept column by column": np.asfortranarray(np.round(RANDOM.normal(0, 5000, (129, 1024)))),
    "NaN payloads, signed zeros and infinities": odd_values(),
    "one byte a number": RANDOM.integers(0, 4, 70_000, dtype=np.uint8),
}


@pytest.mark.parametrize("name", ARRAYS)
@pytest.mark.parametrize("block", [packing.BLOCK, 64 * 1024 + 8])   # one block, and several with a short last one
def test_an_array_comes_back_bit_for_bit_and_smaller(name, block, monkeypatch):
    monkeypatch.setattr(packing, "BLOCK", block)
    array = ARRAYS[name]
    contents = saved(array)
    packed = packing.pack(contents, ".npy")
    assert packed is not None and len(packed) <= packing.WORTH * len(contents)
    assert packing.is_packed(packed) and not packing.is_packed(contents)
    assert packing.unpacked_size(packed[:64]) == len(contents)
    assert packing.unpack(packed) == contents
    head, rest = packing.open_packed(bytes(packed))
    back = packing.array(head, rest)
    want = np.load(io.BytesIO(contents))
    assert back.dtype == want.dtype and back.shape == want.shape and back.flags.writeable
    assert back.flags.f_contiguous == want.flags.f_contiguous
    assert back.tobytes() == want.tobytes() == array.tobytes()


def test_the_shuffle_makes_a_spectrum_smaller_than_zstandard_alone():
    """Grouping the bytes of each number first: 4.2 against 3.2 times on three real two-dimensional maps."""
    contents = saved(ARRAYS["a spectrometer's whole numbers in float64"])
    assert len(packing.pack(contents, ".npy")) < .85 * len(packing.pack(contents, ".bin"))


def test_what_is_not_worth_packing_is_left_as_it_is():
    noise = RANDOM.bytes(200_000)
    assert packing.pack(noise, ".bin") is None                                   # gains nothing
    assert packing.pack(b"x" * (packing.LEAST - 1), ".txt") is None               # small
    assert packing.pack(b"x" * 200_000, ".npz") is None and packing.pack(b"x" * 200_000, ".PDF") is None   # packed already
    assert packing.pack(saved(np.zeros((0, 4))), ".npy") is None


def test_any_other_file_is_packed_as_plain_bytes():
    text = json.dumps([{"shift": index / 7, "name": "é signal"} for index in range(5000)]).encode()
    for contents, suffix in ((text, ".json"), (b"\x93NUMPY not really an array " * 2000, ".npy"),
                             (saved(np.zeros(9000))[:-3], ".npy")):                  # a length its header does not give
        packed = packing.pack(contents, suffix)
        assert packing.unpack(packed) == contents
        head, rest = packing.open_packed(packed)
        assert head == b"" and packing.array(head, rest) is None


@pytest.mark.parametrize("damage", [
    lambda packed: packed[:-9],                                                   # cut short
    lambda packed: packed + b"\0",                                                # something after the last block
    lambda packed: b"NOTPACK1" + packed[8:],                                      # not a packed file
    lambda packed: packed[:20],                                                   # a header and nothing else
    lambda packed: packed[:8] + b"\0" + packed[9:],                               # a width of zero
    lambda packed: packed[:21] + b"\0\0\0\0" + packed[25:],                       # blocks of no bytes
    lambda packed: packed[:13] + (2 ** 40).to_bytes(8, "little") + packed[21:],   # a size the blocks do not fill
])
def test_a_damaged_packed_file_is_an_error_never_other_bytes(damage):
    contents = saved(ARRAYS["float32"])
    damaged = damage(bytes(packing.pack(contents, ".npy")))
    with pytest.raises(packing.PackingError):
        packing.unpack(damaged)


def test_long_record_text_is_packed_and_short_text_stays_text():
    short = json.dumps({"id": "a", "name": "é"})
    assert packing.pack_text(short) is short and packing.unpack_text(short) is short
    long = json.dumps({"id": "b", "rows": [{"name": "méthyl ester", "ppm": index / 3} for index in range(400)]}, ensure_ascii=False)
    kept = packing.pack_text(long)
    assert isinstance(kept, bytes) and len(kept) < len(long) / 4 and packing.unpack_text(kept) == long
    assert packing.unpack_text(memoryview(kept)) == long
    with pytest.raises(packing.PackingError):
        packing.unpack_text(b"not a frame")
