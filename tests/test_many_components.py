"""A crafted header with thousands of components. The GPU path builds its layout per tile, component, resolution and
band in Python, so 49 KB of header claiming 16,384 components cost about 40 s of CPU there before the file went to
OpenJPEG anyway. The GPU path now declines more than 512 components or 16,384 tile-components first (the corpus's
most: 257 components, and 5,772 tile-components among the files the GPU path decodes), and decode() gives exactly
OpenJPEG's result or refusal. Needs libopenjp2 (EJ2K_OPENJPEG); uses the GPU when there is one.
"""
import os
import struct
import sys
import time

import numpy as np
import pytest

os.environ.setdefault("EJ2K_NO_MEASURE", "1")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import exact_gpu_jpeg2000 as ej2k                                  # noqa: E402
from exact_gpu_jpeg2000 import _codestream, _decoder, _openjpeg    # noqa: E402


def seg(code, body):
    return struct.pack(">HH", code, 2 + len(body)) + body


def many(nc, w, h, tw=None, th=None, packets=False):
    """SOC, SIZ (nc unsigned 8-bit components of w x h), COD (no levels with packets=True, so one packet per
    component; else 5), QCD, one tile-part per tile and EOC. packets=True gives every component an empty packet
    (OpenJPEG decodes the image: 128 everywhere); without them OpenJPEG refuses the tile."""
    tw, th = tw or w, th or h
    siz = struct.pack(">HIIIIIIIIH", 0, w, h, 0, 0, tw, th, 0, 0, nc) + bytes([7, 1, 1]) * nc
    cod = bytes([0, 0, 0, 1, 0, 0 if packets else 5, 4, 4, 0, 1])
    out = b"\xff\x4f" + seg(0xFF51, siz) + seg(0xFF52, cod) + seg(0xFF5C, bytes([0x40]) + bytes([0x40]) * 16)
    ntiles = -(-w // tw) * -(-h // th)
    body = bytes(nc) if packets else b""
    for t in range(ntiles):
        out += struct.pack(">HHHIBB", 0xFF90, 10, t, 14 + len(body), 0, 1) + b"\xff\x93" + body
    return out + b"\xff\xd9"


def routes(data):
    yield "GPU route (cpu_below=0)", lambda: ej2k.decode(data, cpu_below=0, to_host=True)
    yield "auto", lambda: ej2k.decode(data, to_host=True)
    yield "decode_batch", lambda: ej2k.decode_batch([data], to_host=True)[0]


def as_openjpeg(data):
    """Every route gives OpenJPEG's samples, or OpenJPEG's refusal."""
    try:
        ref = _openjpeg.decode(data)
    except _openjpeg.OpenJPEGError as e:
        for route, call in routes(data):
            with pytest.raises(ej2k.DecodeError):
                call()
        return str(e)
    for route, call in routes(data):
        img = call()
        assert img.path == "cpu", route
        assert len(img.components) == len(ref.comps) and all(
            np.array_equal(np.asarray(a).astype(np.int64), b) for a, b in zip(img.components, ref.comps)), route
    return None


@pytest.mark.parametrize("size", [1, 64, 256])
def test_16384_components_declined_at_once(size):
    data = many(16384, size, size)
    assert len(data) == 49245
    _codestream.parse(data)                                         # (the headers themselves are fine)
    t = time.perf_counter()
    with pytest.raises(_codestream.Unsupported, match="16384 components x 1 tile"):
        _decoder.prepare(data)
    assert time.perf_counter() - t < 1.0
    assert as_openjpeg(data)                                        # (no packets: OpenJPEG refuses the tile)


@pytest.mark.parametrize("nc,tiles", [(513, 1), (2049, 8)])
def test_over_the_limits_decoded_by_openjpeg(nc, tiles):
    """With packets OpenJPEG decodes them, and so does decode(), on the CPU route: OpenJPEG's own samples."""
    data = many(nc, 8 * tiles, 8, 8, 8, packets=True)
    with pytest.raises(_codestream.Unsupported, match="more than the GPU path takes"):
        _decoder.prepare(data)
    assert as_openjpeg(data) is None


def test_at_the_limits_still_on_the_gpu_path():
    """512 components in one tile, and in 32 tiles (16,384 tile-components): not declined for their count."""
    for data in (many(512, 8, 8, packets=True), many(512, 256, 8, 8, 8, packets=True)):
        try:
            _decoder.prepare(data)
        except _codestream.Unsupported as e:
            assert "more than the GPU path takes" not in str(e)
