"""A TLM marker and a tile with more tile-parts than it lists. OpenJPEG 2.5.4 sizes each tile's tile-part index from a
valid TLM (j2k.c, opj_j2k_build_tp_index_from_tlm) and grows it only when a tile-part's TNsot exceeds the TLM's
count, so a tile-part with TNsot 0 at or past that count is written past the end of the index (opj_j2k_read_sod), a
heap buffer overflow (found by the Mac port's audit 7, confirmed there with AddressSanitizer). Such a file is refused
with DecodeError on every route before OpenJPEG or the GPU touches it (_tpindex). Its twin with TNsot 2, which makes
OpenJPEG drop the TLM, decodes as OpenJPEG decodes it. Needs libopenjp2 (EJ2K_OPENJPEG); uses the GPU when there is
one.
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
from exact_gpu_jpeg2000 import _openjpeg, _selfcheck_data, _tpindex   # noqa: E402


def box(t, body=b"", length=None):
    return struct.pack(">I", 8 + len(body) if length is None else length) + t + body


def base():
    """A self-check case: 6 tiles, one tile-part each, ending with EOC."""
    for name, _n, _sha, b64 in _selfcheck_data.CASES:
        if name == "gray12_lossy_97_tiles":
            return base64.b64decode(b64)
    pytest.skip("self-check case missing")


def tile_parts(cs):
    """(main header, [tile-part bytes], what follows the last tile-part)."""
    p = cs.find(b"\xff\x90")
    main, parts = cs[:p], []
    while cs[p:p + 2] == b"\xff\x90":
        psot = struct.unpack_from(">I", cs, p + 6)[0]
        parts.append(cs[p:p + psot])
        p += psot
    return main, parts, cs[p:]


def tlm(tiles_lengths, stlm=0x60):
    """A TLM segment: Stlm 0x60 is a 2-byte tile number and a 4-byte length per entry; 0x40, no tile number."""
    st = (stlm >> 4) & 3
    body = bytes([0, stlm])
    for t, n in tiles_lengths:
        body += (t.to_bytes(st, "big") if st else b"") + n.to_bytes(4, "big")
    return b"\xff\x55" + struct.pack(">H", 2 + len(body)) + body


def sot(t, psot, tp, tn):
    return b"\xff\x90\x00\x0a" + struct.pack(">HIBB", t, psot, tp, tn)


def split(part, tn):
    """Tile-part `part` as two (TPsot 0 and 1, both with TNsot tn), its data cut in half."""
    t = struct.unpack_from(">H", part, 4)[0]
    sod = part.find(b"\xff\x93", 12) + 2
    head, data = part[12:sod], part[sod:]
    a = head + data[:len(data) // 2]
    b = b"\xff\x93" + data[len(data) // 2:]
    return sot(t, 12 + len(a), 0, tn) + a + sot(t, 12 + len(b), 1, tn) + b


def tlm_split(tn, stlm=0x60, listed=None):
    """The 6-tile case with a TLM listing one tile-part per tile (or `listed` tiles), and tile 0's tile-part split
    in two with TNsot tn."""
    main, parts, rest = tile_parts(base())
    entries = [(struct.unpack_from(">H", p, 4)[0], len(p)) for p in parts]
    if listed is not None:
        entries = [e for e in entries if e[0] in listed]
    return main + tlm(entries, stlm) + split(parts[0], tn) + b"".join(parts[1:]) + rest


def as_jp2(cs):
    h, w = _openjpeg.decode(base()).comps[0].shape
    jp2h = box(b"jp2h", box(b"ihdr", struct.pack(">IIHBBBB", h, w, 1, 11, 7, 0, 0))
               + box(b"colr", bytes([1, 0, 0]) + struct.pack(">I", 17)))
    return (box(b"jP  ", b"\r\n\x87\n") + box(b"ftyp", b"jp2 \0\0\0\0jp2 ") + jp2h + box(b"jp2c", cs))


def routes(data):
    yield "GPU route (cpu_below=0)", lambda: ej2k.decode(data, cpu_below=0, to_host=True)
    yield "auto", lambda: ej2k.decode(data, to_host=True)
    yield "gpu=False", lambda: ej2k.decode(data, gpu=False, to_host=True)
    yield "decode_cpu", lambda: ej2k.decode_cpu(data)
    yield "decode_batch", lambda: ej2k.decode_batch([data], to_host=True)[0]


@pytest.mark.parametrize("wrap", ["j2k", "jp2"])
def test_a_tile_part_past_the_tlm_count_is_refused(wrap):
    data = tlm_split(0)
    data = as_jp2(data) if wrap == "jp2" else data
    assert _tpindex.openjpeg_overflow(data)
    for route, call in routes(data):
        with pytest.raises(ej2k.DecodeError, match="write past the end of a heap buffer"):
            call()
    good = base()
    with pytest.raises(ej2k.DecodeError, match="file 1 of the list: refused"):
        ej2k.decode_batch([good, data], to_host=True)


@pytest.mark.parametrize("case", ["TNsot 2 drops the TLM", "ST 3: the TLM is invalid",
                                  "a tile without an entry: no index", "no TLM"])
def test_the_twins_decode_as_openjpeg_does(case):
    data = {"TNsot 2 drops the TLM": lambda: tlm_split(2),
            "ST 3: the TLM is invalid": lambda: tlm_split(0, stlm=0x70),
            "a tile without an entry: no index": lambda: tlm_split(0, listed=range(1, 6)),
            "no TLM": lambda: tile_parts(base())[0] + split(tile_parts(base())[1][0], 0)
            + b"".join(tile_parts(base())[1][1:]) + tile_parts(base())[2]}[case]()
    assert _tpindex.openjpeg_overflow(data) is None
    ref = _openjpeg.decode(data)
    assert np.array_equal(ref.comps[0], _openjpeg.decode(base()).comps[0])   # (the split changes nothing)
    for route, call in routes(data):
        img = call()
        assert all(np.array_equal(np.asarray(a).astype(np.int64), b) for a, b in zip(img.components, ref.comps)), route


def test_the_predicate_follows_openjpegs_walk():
    """Cases decided without decoding: ST 0 (entries numbered in order) still sizes the index; a tile-part read after
    EOC, or after a last tile-part with Psot 0, is never reached; off the SOT chain every SOT counts."""
    assert _tpindex.openjpeg_overflow(tlm_split(0, stlm=0x40))
    main, parts, rest = tile_parts(base())
    entries = tlm([(struct.unpack_from(">H", p, 4)[0], len(p)) for p in parts])
    extra = sot(0, 14, 1, 0) + b"\xff\x93"
    assert rest[:2] == b"\xff\xd9"
    assert _tpindex.openjpeg_overflow(main + entries + b"".join(parts) + extra) is not None    # (before EOC)
    assert _tpindex.openjpeg_overflow(main + entries + b"".join(parts) + rest + extra) is None
    last = bytearray(parts[-1])
    struct.pack_into(">I", last, 6, 0)
    assert _tpindex.openjpeg_overflow(main + entries + b"".join(parts[:-1]) + bytes(last) + extra) is None
    assert _tpindex.openjpeg_overflow(main + entries + b"".join(parts) + b"\x00\x00" + extra) is not None
