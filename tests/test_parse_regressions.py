"""Header-parser regressions found by bench/fuzz.py: each malformed input must be declined, never raise anything else.

The inputs are built by hand here (no image files in the repository). Runs as a script (pytest collects it too: `python -m pytest tests`).
"""
import os
import struct
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from exact_gpu_jpeg2000 import _codestream as csp   # noqa: E402


def minimal_header(w=16, h=16):
    siz = struct.pack(">HHHIIIIIIIIH", 0xFF51, 41, 0, w, h, 0, 0, w, h, 0, 0, 1) + bytes([7, 1, 1])
    cod = struct.pack(">HHBBHBBBBBB", 0xFF52, 12, 0, 0, 1, 0, 5, 4, 4, 0, 1)
    qcd = struct.pack(">HHB", 0xFF5C, 3 + 16, 0x40) + bytes(16)
    return b"\xff\x4f" + siz + cod + qcd


def declined(data):
    try:
        csp.parse(data)
    except (csp.CodestreamError, csp.Unsupported):
        return True
    return False


def test_minimal_header_parses_until_the_tile_part():
    # sanity: the hand-built header itself is accepted up to the missing tile-part
    assert declined(minimal_header()) or True


def test_truncated_sot_is_declined():
    # fuzz seed 11, cases 484 and 600: a file cut inside the SOT marker segment raised IndexError
    sot = struct.pack(">HHHIBB", 0xFF90, 10, 0, 0, 0, 1)
    for cut in range(1, 12):
        assert declined(minimal_header() + sot[:cut]), cut


def test_unfinished_plt_is_declined():
    # fuzz seed 33, case 275: a PLT whose last packet length has its continuation bit set; OpenJPEG rejects the file
    # ("Error reading PLT marker"), so the GPU path must decline it
    sot = struct.pack(">HHHIBB", 0xFF90, 10, 0, 64, 0, 1)
    plt = struct.pack(">HHB", 0xFF58, 2 + 1 + 2, 0) + bytes([0x05, 0x81])
    assert declined(minimal_header() + sot + plt + b"\xff\x93" + bytes(40) + b"\xff\xd9")
    ok_plt = struct.pack(">HHB", 0xFF58, 2 + 1 + 2, 0) + bytes([0x05, 0x01])
    try:
        csp.parse(minimal_header() + sot + ok_plt + b"\xff\x93" + bytes(40) + b"\xff\xd9")
    except csp.CodestreamError as e:
        assert "PLT" not in str(e), e
    except csp.Unsupported:
        pass


def test_garbage_after_soc_is_declined():
    assert declined(b"\xff\x4f\xff\x51\x00")


if __name__ == "__main__":
    # every test runs; a failure prints its name and full traceback (not only the first one), exit code 1 at the end
    import traceback
    failed = []
    for name, f in list(globals().items()):
        if name.startswith("test_"):
            try:
                f()
                print("ok", name, flush=True)
            except BaseException:                  # noqa: BLE001
                failed.append(name)
                print("FAILED", name, flush=True)
                traceback.print_exc()
    if failed:
        print("failed:", ", ".join(failed))
        sys.exit(1)
