"""What exactness costs in the 9/7 path: time a THROWAWAY build that allows multiply-add contraction (never shipped,
never in the repo). Step 4, 2026-11-29.

python fmad_cost.py <variant> <out.json> <file> [<file> ...]
variant: exact   the shipped build (_arith.NVRTC_OPTIONS: --fmad=false, explicit __fadd_rn/__fmul_rn/__fsub_rn)
         fmad    --fmad=true only (the explicit _rn intrinsics still forbid contraction, so little should change)
         fmad_ops --fmad=true and the _rn intrinsics replaced by plain + - *, so NVRTC may fuse them into FMAs
         ftz     --ftz=true (subnormals flushed, as every build before 0.1.4 was: CuPy's RawModule forced it)
Per file: decode_gpu median of 9 after a warm-up, the summed GPU time of each kernel (CUDA events, synchronised per
launch), and whether the samples still equal OpenJPEG's (with the largest difference if not).
"""
import hashlib
import json
import os
import statistics
import sys
import time

REPO = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, REPO + "/src")
os.environ.setdefault("EJ2K_NO_MEASURE", "1")
import numpy as np                                           # noqa: E402
import cupy as cp                                            # noqa: E402

variant, dst, files = sys.argv[1], sys.argv[2], sys.argv[3:]
from exact_gpu_jpeg2000 import _arith                        # noqa: E402
_compile = _arith.compile_module
PRE = ("__device__ __forceinline__ float ej_add(float a, float b) { return a + b; }\n"
       "__device__ __forceinline__ float ej_sub(float a, float b) { return a - b; }\n"
       "__device__ __forceinline__ float ej_mul(float a, float b) { return a * b; }\n")


def raw(code, options=_arith.NVRTC_OPTIONS):
    if variant in ("fmad", "fmad_ops"):
        options = tuple("--fmad=true" if o == "--fmad=false" else o for o in options)
    if variant == "ftz":
        options = tuple("--ftz=true" if o == "--ftz=false" else o for o in options)
    if variant == "fmad_ops":
        code = PRE + code.replace("__fadd_rn(", "ej_add(").replace("__fsub_rn(", "ej_sub(").replace("__fmul_rn(",
                                                                                                   "ej_mul(")
    print("NVRTC options:", options, flush=True)
    return _compile(code, options)


_arith.compile_module = raw
from exact_gpu_jpeg2000 import _decoder, _openjpeg          # noqa: E402

kern = {}
on = [False]
real_module = _decoder._module


class K:
    def __init__(self, fn, name):
        self.fn, self.name = fn, name

    def __call__(self, *a, **k):
        if not on[0]:
            return self.fn(*a, **k)
        cp.cuda.Device().synchronize()
        e0, e1 = cp.cuda.Event(), cp.cuda.Event()
        e0.record()
        self.fn(*a, **k)
        e1.record()
        e1.synchronize()
        kern.setdefault(self.name, []).append(1e-3 * cp.cuda.get_elapsed_time(e0, e1))


class M:
    def __init__(self, m):
        self.m = m

    def get_function(self, n):
        return K(self.m.get_function(n), n)

    def __getattr__(self, n):                       # get_global and the rest: the module's own
        return getattr(self.m, n)


_decoder._module = lambda: M(real_module())
out = []
for p in files:
    data = open(p, "rb").read()
    ref = _openjpeg.decode(data)
    img = _decoder.decode_gpu(data)
    maxd = 0
    for a, b in zip(ref.comps, img.components):
        maxd = max(maxd, int(np.abs(np.asarray(a, np.int64) - b.get().astype(np.int64)).max()))
    ts = []
    for _ in range(9):
        img = None
        cp.cuda.Device().synchronize()
        t0 = time.perf_counter()
        img = _decoder.decode_gpu(data)
        cp.cuda.Device().synchronize()
        ts.append(time.perf_counter() - t0)
    per = []
    for _ in range(5):
        kern.clear()
        on[0] = True
        img = None
        img = _decoder.decode_gpu(data)
        on[0] = False
        per.append({k: sum(v) for k, v in kern.items()})
    r = dict(file=p, variant=variant, ms=1e3 * statistics.median(ts), min_ms=1e3 * min(ts), identical=maxd == 0,
             max_diff=maxd, kernels_ms={k: 1e3 * statistics.median([d[k] for d in per]) for k in per[0]})
    print(json.dumps(r), flush=True)
    out.append(r)
    img = None
json.dump(out, open(dst, "w"), indent=1)
