"""Time the GPU decode of one or more files (after warm-up), with a per-stage split by CUDA events.

python bench/one_file.py <file> [<file> ...] [--repeat N]
Prints total wall time per decode (median), the host part, and each kernel stage; checks identity against
OpenJPEG once per file.
"""
import argparse
import hashlib
import os
import statistics
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import cupy as cp                                          # noqa: E402
from exact_gpu_jpeg2000 import _decoder, _openjpeg        # noqa: E402


def h_of(comps):
    h = hashlib.sha256()
    for c in comps:
        h.update((c.get() if hasattr(c, "get") else c).astype("<i4").tobytes())
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("--repeat", type=int, default=5)
    a = ap.parse_args()
    for p in a.files:
        data = open(p, "rb").read()
        ref = _openjpeg.decode(data)
        img = _decoder.decode_gpu(data)
        same = h_of(img.components) == h_of(ref.comps)
        ts = []
        prof = _decoder.PROFILE
        _decoder.PROFILE = {}
        for _ in range(a.repeat):
            cp.cuda.Device().synchronize()
            t0 = time.perf_counter()
            img = _decoder.decode_gpu(data)
            cp.cuda.Device().synchronize()
            ts.append(time.perf_counter() - t0)
        stages = _decoder.PROFILE
        _decoder.PROFILE = prof
        px = (img.x1 - img.x0) * (img.y1 - img.y0)
        print(f"{os.path.basename(p)}: {px / 1e6:.1f} MP, identical={same}, GPU decode median "
              f"{1e3 * statistics.median(ts):.1f} ms (min {1e3 * min(ts):.1f})")
        for k, v in stages.items():
            print(f"   {k:14s} {1e3 * statistics.median(v):8.2f} ms")


if __name__ == "__main__":
    main()
