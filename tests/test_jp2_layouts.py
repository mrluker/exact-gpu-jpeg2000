"""JP2 header boxes outside the jp2h box. OpenJPEG 2.5.4's state after an unknown box is JP2_STATE_UNKNOWN,
0x7fffffff, every bit, its header bit included (jp2.h). So after any unknown box (here a free box), or after the
first header box it skips outside jp2h, OpenJPEG applies a header box outside jp2h, even one before jp2h. Before
0.1.1 the GPU path skipped such a palette and decoded the codestream's own components. Now any header box outside
jp2h sends the file to OpenJPEG. On every route the result must be OpenJPEG's: the same components and samples, or
the same refusal. Needs libopenjp2 (EJ2K_OPENJPEG); uses the GPU when there is one.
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
        if name == "rgb8_lossy_97_ict":                          # 180 x 120, 3 components, 8 bits
            return base64.b64decode(b64)
    pytest.skip("self-check case missing")


def box(t, body=b""):
    return struct.pack(">I", 8 + len(body)) + t + body


SIG = box(b"jP  ", b"\r\n\x87\n")
FTYP = box(b"ftyp", b"jp2 " + b"\0\0\0\0" + b"jp2 ")
IHDR = box(b"ihdr", struct.pack(">IIHBBBB", 120, 180, 3, 7, 7, 0, 0))
COLR = box(b"colr", bytes([1, 0, 0]) + struct.pack(">I", 16))
JP2H = box(b"jp2h", IHDR + COLR)
FREE = box(b"free")


def pclr(npc, signed=False):
    """A palette of 256 entries, entry k of channel c = k (8 bits)."""
    body = struct.pack(">HB", 256, npc) + bytes([7 | (0x80 if signed else 0)] * npc)
    return box(b"pclr", body + bytes(k for k in range(256) for _ in range(npc)))


def cmap(npc):
    return box(b"cmap", b"".join(struct.pack(">HBB", 0, 1, i) for i in range(npc)))


LAYOUTS = {
    # (a) a free box, then a signed one-channel palette before jp2h: OpenJPEG applies it (1 component)
    "free box, signed palette before jp2h": lambda cs: SIG + FTYP + FREE + pclr(1, True) + cmap(1) + JP2H
    + box(b"jp2c", cs),
    # (b) the same with 255 palette channels (255 components)
    "free box, 255-channel palette before jp2h": lambda cs: SIG + FTYP + FREE + pclr(255) + cmap(255) + JP2H
    + box(b"jp2c", cs),
    # (c) pclr and cmap before jp2h with no unknown box: OpenJPEG skips the pclr, then refuses the cmap
    "palette before jp2h, no unknown box": lambda cs: SIG + FTYP + pclr(1) + cmap(1) + JP2H + box(b"jp2c", cs),
}


def routes(data):
    yield "GPU route (cpu_below=0)", lambda: ej2k.decode(data, cpu_below=0, to_host=True)
    yield "auto", lambda: ej2k.decode(data, to_host=True)
    yield "gpu=False", lambda: ej2k.decode(data, gpu=False, to_host=True)
    yield "decode_batch", lambda: ej2k.decode_batch([data], to_host=True)[0]


@pytest.mark.parametrize("name", list(LAYOUTS))
def test_header_boxes_outside_jp2h_give_openjpegs_result(name):
    data = LAYOUTS[name](codestream())
    with pytest.raises(_codestream.Unsupported):                # (the GPU path never decodes these itself)
        _codestream.parse_jp2(data)
    try:
        ref = _openjpeg.decode(data)
    except _openjpeg.OpenJPEGError as e:
        ref, why = None, str(e)
    for route, call in routes(data):
        if ref is None:
            with pytest.raises(ej2k.DecodeError) as e:
                call()
            assert str(e.value).endswith(why), (name, route, str(e.value))
            continue
        img = call()
        assert img.path == "cpu", (name, route, img.path)
        assert len(img.components) == len(ref.comps), (name, route)
        for a, b in zip(img.components, ref.comps):
            assert a.shape == b.shape and np.array_equal(np.asarray(a).astype(np.int64), b), (name, route)


def test_layouts_as_openjpeg_reads_them():
    """What OpenJPEG itself does with the three layouts (the premise of the test above)."""
    cs = codestream()
    a = _openjpeg.decode(LAYOUTS["free box, signed palette before jp2h"](cs))
    assert len(a.comps) == 1 and a.info[0]["sgnd"] == 1 and int(a.comps[0].max()) > 127
    assert len(_openjpeg.decode(LAYOUTS["free box, 255-channel palette before jp2h"](cs)).comps) == 255
    with pytest.raises(_openjpeg.OpenJPEGError, match="PCLR box before the CMAP"):
        _openjpeg.decode(LAYOUTS["palette before jp2h, no unknown box"](cs))
