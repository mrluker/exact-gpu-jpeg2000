"""Arithmetic check: OpenJPEG 2.5.4's floating-point operations, done on the GPU the way this library's kernels do
them, compared bit for bit with NumPy float32 (IEEE single precision, round to nearest even, subnormals kept: what
OpenJPEG's MSVC x86-64 build computes) on 65,536 cases.

The 9/7 lifting step and its line end, the K and 2/K scaling, the three ICT expressions, dequantisation
(int -> float, times the step), lrintf-style rounding (ties to even); then canaries that only hold under the
compiler options this library sets: a plain-operator multiply-add (a contracted build fuses it), subnormal products
and sums (a flush-to-zero build zeroes them) and a plain division (an approximate-division build differs). A run
with --fmad=true, --ftz=true or --prec-div=false must fail (tests/test_arith.py).

The result is cached per toolchain: the CUDA driver version, the NVRTC version, the device's compute capability,
the NVRTC options and this file's own SHA-256; any change runs it again. When it fails, 9/7 (lossy) files go to
OpenJPEG, with the reason in device_report()["arithmetic_check"]; 5/3 (lossless) decoding uses no float and stays
on the GPU.
"""
import hashlib
import json
import os
import re
import time

import numpy as np

# The NVRTC options of every kernel: no multiply-add contraction, subnormals kept, IEEE division and square root.
NVRTC_OPTIONS = ("--std=c++14", "--fmad=false", "--ftz=false", "--prec-div=true", "--prec-sqrt=true")
N_CASES = 65536
SEED = 20261202

OPS = ["lift", "lift_end", "scale", "ict_r", "ict_g", "ict_b", "dequant", "rint",
       "plain_madd", "plain_mul_sub", "sub_mul", "sub_add", "plain_div"]

_CHECK_SRC = r"""
@@DEFINES@@
extern "C" __global__ void arith_check(const float *A, const float *B, const float *C, const int *D,
                                       const int *OP, unsigned *OUT, int n)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float a = A[i], b = B[i], c = C[i];
    const int d = D[i];
    const float coefs[4] = { EJ_ALPHA, EJ_BETA, EJ_GAMMA, EJ_DELTA };
    const float k = coefs[d & 3];
    float r = 0.0f;
    switch (OP[i]) {
    case 0: r = __fadd_rn(a, __fmul_rn(__fadd_rn(b, c), k)); break;          // w + ((l + r) * c)
    case 1: r = __fadd_rn(a, __fmul_rn(b, __fadd_rn(k, k))); break;          // w + (l * (c + c))
    case 2: r = __fmul_rn(a, (d & 4) ? EJ_K : EJ_TWO_INVK); break;           // scale lows by K, highs by 2/K
    case 3: r = __fadd_rn(a, __fmul_rn(c, 1.402f)); break;                    // ICT R = Y + 1.402 V
    case 4: r = __fsub_rn(__fsub_rn(a, __fmul_rn(b, 0.34413f)), __fmul_rn(c, 0.71414f)); break;
    case 5: r = __fadd_rn(a, __fmul_rn(b, 1.772f)); break;                    // ICT B = Y + 1.772 U
    case 6: r = __fmul_rn(__int2float_rn(d), b); break;                       // dequantise: (float)q * (0.5f * step)
    case 7: OUT[i] = (unsigned)__float2int_rn(a); return;                     // lrintf, ties to even
    case 8: r = a + b * c; break;                                             // canary: contraction
    case 9: r = a * b - c * a; break;                                         // canary: contraction
    case 10: r = __fmul_rn(a, b); break;                                      // canary: subnormal product
    case 11: r = __fadd_rn(a, b); break;                                      // canary: subnormal sum
    case 12: r = a / b; break;                                                // canary: IEEE division
    }
    OUT[i] = __float_as_uint(r);
}
"""


def _defines():
    """The 9/7 constants exactly as _kernels.cu defines them (read from it, so the check uses the shipped values)."""
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "_kernels.cu"), encoding="utf-8") as f:
        src = f.read()
    lines = re.findall(r"^#define EJ_(?:K|TWO_INVK|ALPHA|BETA|GAMMA|DELTA)\s.*$", src, re.M)
    assert len(lines) == 6, lines
    vals = {}
    for ln in lines:
        name, val = ln.split(None, 2)[1:]
        vals[name] = np.float32(float(val.strip("()f ").rstrip("f")))
    return "\n".join(lines), vals


def _f32(bits):
    return np.asarray(bits, dtype=np.uint32).view(np.float32)


def cases():
    """The inputs: per operation a share of N_CASES, from a fixed seed, with the edge values each one needs."""
    rng = np.random.default_rng(SEED)
    n_op = N_CASES // len(OPS)
    A, B, C, D, OP = [], [], [], [], []

    def finite_bits(n, lo_exp=-20, hi_exp=20):
        # random signs and mantissas over a range of exponents, plus every exponent's edges
        e = rng.integers(lo_exp + 127, hi_exp + 127, n, dtype=np.int64)
        m = rng.integers(0, 1 << 23, n, dtype=np.int64)
        s = rng.integers(0, 2, n, dtype=np.int64)
        return _f32((s << 31) | (e << 23) | m)

    for k, op in enumerate(OPS):
        rest = N_CASES - n_op * (len(OPS) - 1) if k == len(OPS) - 1 else n_op
        a, b, c = finite_bits(rest), finite_bits(rest), finite_bits(rest)
        d = rng.integers(-(1 << 31), (1 << 31) - 1, rest, dtype=np.int64).astype(np.int32)
        if op == "rint":
            h = rest // 2                                       # half the cases exact ties k + 0.5
            ties = (rng.integers(-(1 << 22), 1 << 22, h) + 0.5).astype(np.float32)
            a = np.concatenate([ties, finite_bits(rest - h, -10, 30)])
        if op == "dequant":
            b = finite_bits(rest, -40, 5)                       # step sizes, as small as the format allows and less
        if op in ("sub_mul", "sub_add"):
            a = finite_bits(rest, -126, -60)                    # products and sums that land below 2^-126
            b = finite_bits(rest, -126, -60) if op == "sub_add" else finite_bits(rest, -60, -1)
            if op == "sub_add":
                a = _f32(rng.integers(1, 1 << 23, rest, dtype=np.int64) | (rng.integers(0, 2, rest) << 31))
                b = _f32(rng.integers(1, 1 << 23, rest, dtype=np.int64) | (rng.integers(0, 2, rest) << 31))
        if op == "plain_div":
            b = finite_bits(rest, -20, 20)
        A.append(a), B.append(b), C.append(c), D.append(d), OP.append(np.full(rest, k, np.int32))
    return (np.concatenate(A).astype(np.float32), np.concatenate(B).astype(np.float32),
            np.concatenate(C).astype(np.float32), np.concatenate(D).astype(np.int32), np.concatenate(OP))


def reference(A, B, C, D, OP):
    """What OpenJPEG's own C computes, in NumPy float32: every operation rounded on its own, subnormals kept."""
    _, v = _defines()
    f = np.float32
    coefs = np.array([v["EJ_ALPHA"], v["EJ_BETA"], v["EJ_GAMMA"], v["EJ_DELTA"]], np.float32)
    k = coefs[D & 3]
    out = np.zeros(len(A), np.uint32)
    with np.errstate(all="ignore"):
        r = np.zeros(len(A), np.float32)
        sel = lambda i: OP == i
        m = sel(0); r[m] = A[m] + (B[m] + C[m]) * k[m]
        m = sel(1); r[m] = A[m] + B[m] * (k[m] + k[m])
        m = sel(2); r[m] = A[m] * np.where(D[m] & 4, v["EJ_K"], v["EJ_TWO_INVK"]).astype(np.float32)
        m = sel(3); r[m] = A[m] + C[m] * f(1.402)
        m = sel(4); r[m] = (A[m] - B[m] * f(0.34413)) - C[m] * f(0.71414)
        m = sel(5); r[m] = A[m] + B[m] * f(1.772)
        m = sel(6); r[m] = D[m].astype(np.float32) * B[m]
        m = sel(8); r[m] = A[m] + B[m] * C[m]
        m = sel(9); r[m] = A[m] * B[m] - C[m] * A[m]
        m = sel(10); r[m] = A[m] * B[m]
        m = sel(11); r[m] = A[m] + B[m]
        m = sel(12); r[m] = A[m] / B[m]
        out[:] = r.view(np.uint32)
        m = sel(7)                                              # rint: ties to even, saturating as cvt.rni.s32 does
        x = np.rint(A[m].astype(np.float64))
        x = np.where(np.isnan(x), 0, np.clip(x, -(1 << 31), (1 << 31) - 1))
        out[m] = x.astype(np.int64).astype(np.int32).view(np.uint32)
    return out


def source_hash():
    with open(os.path.abspath(__file__), "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def key(options=NVRTC_OPTIONS):
    import cupy as cp
    dev = cp.cuda.Device()
    return {"driver": cp.cuda.runtime.driverGetVersion(), "nvrtc": list(cp.cuda.nvrtc.getVersion()),
            "compute_capability": dev.compute_capability, "options": list(options), "check_sha256": source_hash()}


def compile_module(source, options=NVRTC_OPTIONS):
    """Compile CUDA source with exactly these NVRTC options and load it. CuPy's RawModule appends -ftz=true to every
    compile (cupy/cuda/compiler.py, _compile_with_cache_cuda), which flushes subnormal floats to zero; OpenJPEG keeps
    them. So the library calls NVRTC through cupy.cuda.compiler.compile_using_nvrtc, which adds only the target
    architecture, and keeps the result in a cache of its own (next to the routing settings), keyed on the source,
    the options, the NVRTC version, the architecture and the CuPy version."""
    import cupy as cp
    from cupy.cuda import compiler, function
    arch = compiler._get_arch()
    k = hashlib.sha256(json.dumps([source, list(options), list(cp.cuda.nvrtc.getVersion()), str(arch),
                                   cp.__version__]).encode()).hexdigest()
    path = os.path.join(os.path.dirname(_cache_path()), "kernels", k + ".bin")
    mod = function.Module()
    try:
        with open(path, "rb") as f:
            mod.load(f.read())
        return mod
    except (OSError, cp.cuda.driver.CUDADriverError):
        mod = function.Module()
    obj, _ = compiler.compile_using_nvrtc(source, tuple(options), arch=arch)
    obj = obj if isinstance(obj, bytes) else obj.encode()
    mod.load(obj)
    try:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        tmp = path + f".{os.getpid()}.tmp"
        with open(tmp, "wb") as f:
            f.write(obj)
        os.replace(tmp, path)
    except OSError:
        pass                                                    # no writable cache: compiled again next time
    return mod


def run(options=NVRTC_OPTIONS):
    """Run the check now with these NVRTC options; returns the report (passed, cases, per-operation mismatches)."""
    import cupy as cp
    t0 = time.perf_counter()
    defs, _ = _defines()
    mod = compile_module(_CHECK_SRC.replace("@@DEFINES@@", defs), tuple(options))
    fn = mod.get_function("arith_check")
    A, B, C, D, OP = cases()
    n = len(A)
    out = cp.empty(n, cp.uint32)
    fn(((n + 255) // 256,), (256,), (cp.asarray(A), cp.asarray(B), cp.asarray(C), cp.asarray(D), cp.asarray(OP),
                                     out, np.int32(n)))
    got = out.get()
    want = reference(A, B, C, D, OP)
    bad = got != want
    per_op = {op: int(bad[OP == i].sum()) for i, op in enumerate(OPS) if bad[OP == i].any()}
    rep = {"passed": not bad.any(), "cases": n, "mismatches": int(bad.sum()), "by_operation": per_op,
           "seconds": round(time.perf_counter() - t0, 3)}
    if bad.any():
        i = int(np.flatnonzero(bad)[0])
        rep["first"] = {"operation": OPS[OP[i]], "a": float(A[i]), "b": float(B[i]), "c": float(C[i]),
                        "d": int(D[i]), "gpu_bits": hex(int(got[i])), "reference_bits": hex(int(want[i]))}
    return rep


def _cache_path():
    base = os.environ.get("EJ2K_SETTINGS_DIR") or os.path.join(
        os.environ.get("LOCALAPPDATA") or os.path.join(os.path.expanduser("~"), ".cache"), "exact_gpu_jpeg2000")
    return os.path.join(base, "arithmetic_check.json")


def cached():
    """The check for this toolchain: from the cache when its key matches, else run now and cache it."""
    k = key()
    p = _cache_path()
    try:
        with open(p, encoding="utf-8") as f:
            c = json.load(f)
        if isinstance(c, dict) and c.get("key") == k and isinstance(c.get("report"), dict):
            return dict(c["report"], key=k, from_cache=True)
    except (OSError, ValueError, KeyError, TypeError):
        pass                                                    # (a damaged or foreign file: no cache)
    rep = run()
    try:
        os.makedirs(os.path.dirname(p), exist_ok=True)
        tmp = p + f".{os.getpid()}.tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump({"key": k, "report": rep}, f, indent=1)
        os.replace(tmp, p)
    except OSError:
        pass                                                    # a read-only home: the check simply runs each time
    return dict(rep, key=k, from_cache=False)
