"""What follows a JP2 file's codestream. When a decode ends, OpenJPEG 2.5.4 runs its box walk again from just after
EOC (jp2.c, opj_jp2_end_decompress), and it fails the decode on a box it cannot read there: a second file, an ftyp
box, a malformed header box, a length under 8, an XL length with a low word of 0, a known box past the end. That
holds after the jp2c box, inside jp2c after EOC, and under a jp2c with LBox 0. The GPU path used to stop at the
codestream and return an image where OpenJPEG fails. It now decodes only a tail OpenJPEG certainly accepts (fewer
than 8 bytes, or regular boxes OpenJPEG has no handler for) and leaves the rest to OpenJPEG. On every route the
result must be OpenJPEG's. Needs libopenjp2 (EJ2K_OPENJPEG); uses the GPU when there is one.
"""
import base64
import os
import struct
import sys

import numpy as np
import pytest

os.environ.setdefault("EJ2K_NO_MEASURE", "1")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import exact_gpu_jpeg2000 as ej2k                                  # noqa: E402
from exact_gpu_jpeg2000 import _codestream, _openjpeg, _selfcheck_data   # noqa: E402


def codestream():
    for name, _n, _sha, b64 in _selfcheck_data.CASES:
        if name == "rgb8_lossy_97_ict":                          # 180 x 120, 3 components, ends with EOC
            return base64.b64decode(b64)
    pytest.skip("self-check case missing")


def box(t, body=b"", length=None):
    return struct.pack(">I", 8 + len(body) if length is None else length) + t + body


SIG = box(b"jP  ", b"\r\n\x87\n")
FTYP = box(b"ftyp", b"jp2 \0\0\0\0jp2 ")
JP2H = box(b"jp2h", box(b"ihdr", struct.pack(">IIHBBBB", 120, 180, 3, 7, 7, 0, 0))
           + box(b"colr", bytes([1, 0, 0]) + struct.pack(">I", 16)))


def plain(cs):
    return SIG + FTYP + JP2H + box(b"jp2c", cs)


BAD = {                                  # OpenJPEG fails the decode on each, in each placement
    "a second file": lambda cs: plain(cs),
    "an ftyp box": lambda cs: FTYP,
    "a colr box of 2 bytes": lambda cs: box(b"colr", b"\x01\x00"),
    "a cmap box without pclr": lambda cs: box(b"cmap", struct.pack(">HBB", 0, 1, 0)),
    "LBox 5": lambda cs: struct.pack(">I", 5) + b"freex",
    "an XL length with a low word of 0": lambda cs: struct.pack(">I", 1) + b"free" + bytes(8),
    "a pclr box past the end": lambda cs: box(b"pclr", struct.pack(">HB", 4, 1) + b"\x07" + bytes(4), length=200),
}
GOOD = {                                 # OpenJPEG decodes each, and so does the GPU path
    "an xml box": lambda cs: box(b"xml ", b"<a/>"),
    "7 bytes": lambda cs: bytes(range(1, 8)),
    "uuid and xml boxes": lambda cs: box(b"uuid", bytes(16)) + box(b"xml ", b"<b/>"),
}
PLACES = {
    "after jp2c": lambda cs, t: plain(cs) + t,
    "inside jp2c after EOC": lambda cs, t: SIG + FTYP + JP2H + box(b"jp2c", cs + t),
    "under a jp2c with LBox 0": lambda cs, t: SIG + FTYP + JP2H + box(b"jp2c", cs + t, length=0),
}


def routes(data):
    yield "GPU route (cpu_below=0)", lambda: ej2k.decode(data, cpu_below=0, to_host=True)
    yield "auto", lambda: ej2k.decode(data, to_host=True)
    yield "gpu=False", lambda: ej2k.decode(data, gpu=False, to_host=True)
    yield "decode_batch", lambda: ej2k.decode_batch([data], to_host=True)[0]


@pytest.mark.parametrize("place", list(PLACES))
@pytest.mark.parametrize("tail", list(BAD))
def test_a_tail_openjpeg_fails_on_is_refused(tail, place):
    cs = codestream()
    data = PLACES[place](cs, BAD[tail](cs))
    with pytest.raises(_openjpeg.OpenJPEGError, match="opj_end_decompress"):
        _openjpeg.decode(data)
    with pytest.raises(_codestream.Unsupported):                # (the GPU path leaves it to OpenJPEG)
        _codestream.parse(data)
    for route, call in routes(data):
        with pytest.raises(ej2k.DecodeError, match="opj_end_decompress"):
            call()


@pytest.mark.parametrize("place", list(PLACES))
@pytest.mark.parametrize("tail", list(GOOD))
def test_a_regular_tail_decodes_as_openjpeg_does(tail, place):
    cs = codestream()
    data = PLACES[place](cs, GOOD[tail](cs))
    ref = _openjpeg.decode(data)
    _codestream.parse(data)                                     # (accepted for the GPU)
    for route, call in routes(data):
        img = call()
        assert len(img.components) == len(ref.comps), (route,)
        assert all(np.array_equal(np.asarray(a).astype(np.int64), b) for a, b in zip(img.components, ref.comps)), route


def psot0_codestream():
    """A 6-tile codestream (a self-check case) with TNsot 0 on every tile-part and the last tile-part's Psot 0."""
    for name, _n, _sha, b64 in _selfcheck_data.CASES:
        if name == "gray12_lossy_97_tiles":
            cs = bytearray(base64.b64decode(b64))
            break
    else:
        pytest.skip("self-check case missing")
    p, last = bytes(cs).find(b"\xff\x90"), None
    while p + 12 <= len(cs) and cs[p:p + 2] == b"\xff\x90":
        cs[p + 11] = 0                                          # TNsot 0
        last = p
        psot = struct.unpack_from(">I", cs, p + 6)[0]
        if psot == 0:
            break
        p += psot
    struct.pack_into(">I", cs, last + 6, 0)                     # the last tile-part to the end
    return bytes(cs)


def psot0_jp2(cs, after=b""):
    ref = _openjpeg.decode(cs)
    h, w = ref.comps[0].shape
    jp2h = box(b"jp2h", box(b"ihdr", struct.pack(">IIHBBBB", h, w, 1, 11, 7, 0, 0))
               + box(b"colr", bytes([1, 0, 0]) + struct.pack(">I", 17)))
    return SIG + FTYP + jp2h + box(b"jp2c", cs) + after


@pytest.mark.parametrize("after", ["nothing", "1 byte", "an xml box"])
def test_last_psot_0_reads_to_the_end_of_the_file(after):
    """OpenJPEG reads a last tile-part with Psot 0 to the end of the file, not of the jp2c box (j2k.c
    opj_j2k_read_sod). With anything after jp2c it finds no EOC, and the tiles still waiting (TNsot 0) stay zero.
    The GPU path takes such a file only when jp2c ends it; every route gives OpenJPEG's samples."""
    cs = psot0_codestream()
    data = psot0_jp2(cs, {"nothing": b"", "1 byte": b"\x00", "an xml box": box(b"xml ", b"<a/>")}[after])
    ref = _openjpeg.decode(data)
    if after == "nothing":
        _codestream.parse(data)                                 # (GPU-eligible)
        assert np.array_equal(ref.comps[0], _openjpeg.decode(cs).comps[0])
    else:
        with pytest.raises(_codestream.Unsupported):
            _codestream.parse(data)
        assert not np.array_equal(ref.comps[0], _openjpeg.decode(cs).comps[0])   # (OpenJPEG's zeros)
    for route, call in routes(data):
        img = call()
        assert all(np.array_equal(np.asarray(a).astype(np.int64), b) for a, b in zip(img.components, ref.comps)), route
