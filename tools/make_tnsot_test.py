"""Make tests/data/tnsot_020.j2k: one 64 x 64 tile in three tile-parts whose TNsot fields read 0, 2, 0 (only the second
part declares a count, and a smaller one than there are parts: OpenJPEG stops after that part). The image is a synthetic
pattern (make_selfcheck.py's, fixed seed: no photo or third-party content), encoded by OpenJPEG 2.5.4's opj_compress
with one tile-part per resolution (-TP R, 3 resolutions); then the three TNsot bytes are rewritten.

python -I tools/make_tnsot_test.py <opj_compress.exe>
Prints the file's SHA-256 (tests/data/README.md records it)."""
import hashlib
import os
import struct
import subprocess
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from make_selfcheck import pattern                          # noqa: E402

OUT = os.path.join(HERE, "..", "tests", "data", "tnsot_020.j2k")


def main():
    opj = sys.argv[1]
    img = np.ascontiguousarray(pattern(64, 64, 1, 8, seed=20)[:, :, 0].astype(np.uint8))
    with tempfile.TemporaryDirectory() as t:
        src, dst = os.path.join(t, "p.pgm"), os.path.join(t, "p.j2k")
        with open(src, "wb") as f:
            f.write(b"P5\n64 64\n255\n" + img.tobytes())
        subprocess.run([opj, "-i", src, "-o", dst, "-n", "3", "-TP", "R"], check=True, capture_output=True)
        data = bytearray(open(dst, "rb").read())
    sots = []
    i = 0
    while True:
        i = data.find(b"\xff\x90", i)
        if i < 0:
            break
        sots.append(i)
        i += 2
    assert len(sots) == 3, f"expected 3 tile-parts, got {len(sots)}"
    for k, tn in zip(sots, (0, 2, 0)):
        isot, psot, tpsot = struct.unpack(">HIB", data[k + 4:k + 11])
        assert isot == 0
        data[k + 11] = tn                                       # TNsot
    open(OUT, "wb").write(bytes(data))
    print(os.path.normpath(OUT), len(data), "bytes, sha256", hashlib.sha256(bytes(data)).hexdigest())


if __name__ == "__main__":
    main()
