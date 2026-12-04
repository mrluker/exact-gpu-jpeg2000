"""The GPU decode of one JPEG 2000 file: parse on the host, everything from Tier-2 on the GPU.

decode_gpu(data) returns a GpuImage, or raises Unsupported / CodestreamError / GpuDeclined with a reason;
the public decode() turns those into OpenJPEG's own result (_openjpeg.decode) and says why.

Its rules and arithmetic follow OpenJPEG 2.5.4 (tcd.c, t1.c, dwt.c, mct.c, j2k.c), BSD 2-clause: see
licenses/OpenJPEG-LICENSE.txt and licenses/OpenJPEG-file-notices.txt.
"""
from __future__ import annotations

import os
import threading
import weakref
from dataclasses import dataclass, field

from . import _env

import numpy as np

from . import _codestream as csp
from . import _arith, _geometry, _native, _packets
from ._codestream import CodestreamError, Unsupported

ERR_NAMES = {
    0: "SOP marker missing where the COD says there is one (OpenJPEG warns)",
    1: "EPH marker missing (OpenJPEG fails)",
    2: "packet header reads past the tile data",
    3: "code-block segment runs past the tile data (OpenJPEG fails in its default strict mode)",
    4: "code-block length field over 32 bits (OpenJPEG fails)",
    5: "more coding segments in a code-block than this version handles",
    6: "more data chunks than allocated",
    7: "zero-bitplane count beyond the band's bit depth",
    8: "ROI shift plus bit-planes of 31 or more (OpenJPEG fails the tile)",
    9: "packet data ends before the tile data ends (unused bytes; not an error)",
    10: "empty packet header with data (OpenJPEG fails)",
    11: "PTERM check failure (OpenJPEG warns)",
    12: "tag tree deeper than 31 levels",
    13: "a value outside the int32 range where OpenJPEG's own builds or platforms differ (a 5/3 lifting sum, or "
        "a 9/7 sample of exactly 2^31)",
}
NONFATAL = 1 << 9

# Stage timing for bench/one_file.py: a dict -> per-stage lists of seconds (CUDA events); None = off.
PROFILE = None
# Tier-2 route: EJ2K_TIER2=auto (default: the native CPU helper when it loads, else the GPU kernel), cpu (the helper;
# the GPU kernel if it is missing), or gpu (always the GPU kernel). Both run the same source (_t2_core.h).
TIER2_PIN = os.environ.get("EJ2K_TIER2", "auto").lower()
NATIVE_T2 = TIER2_PIN != "gpu" and os.environ.get("EJ2K_T2") != "off"


def tier2_route():
    """(route, why) for device_report."""
    if not NATIVE_T2:
        return "GPU kernel", "pinned by EJ2K_TIER2=gpu" if TIER2_PIN == "gpu" else "native helper disabled"
    if _native.load() is None:
        return "GPU kernel", "native helper (ej2k_t2) not found or not loadable: fallback"
    return "native helper (CPU)", f"EJ2K_TIER2={TIER2_PIN}; faster than one GPU thread per tile"


# share of the free GPU memory one decode may plan to use (else the file goes to OpenJPEG)
BUDGET_FRACTION = _env.num("EJ2K_GPU_BUDGET", 0.8, float, 0.01, 1.0)   # share of the free GPU memory one decode may plan for
GPU_MEMORY_MB = _env.num("EJ2K_GPU_MEMORY_MB", 0, int, 0)      # when set: act as if the card had this much memory


def free_gpu_bytes():
    """GPU memory a decode may count on: free device memory plus CuPy's cached blocks, and with EJ2K_GPU_MEMORY_MB
    no more than that amount minus what CuPy already holds in use (to plan as a smaller card would)."""
    import cupy as cp
    pool = cp.get_default_memory_pool()
    free = cp.cuda.runtime.memGetInfo()[0] + pool.free_bytes()
    if GPU_MEMORY_MB:
        free = min(free, max(0, (GPU_MEMORY_MB << 20) - pool.used_bytes()))
    return free
# Tier-1 route per decode, five kernels from the same generated code (measured on a GTX 1070 over sizes and bit
# depths with a development probe (not in this tree), again after the step 5 code-size change and again with the
# one-per-warp queue, median of 5 per route, 2026-11-30; bench/results/HISTORY.md steps 5 and 10). Step 10 numbers:
# - lossy, up to T1_SMEM_LOSSY_MAX_CB code-blocks and T1_SMEM_PASSES passes: "shared_opj" (0.5 MP, 480 blocks: 5.9 ms
#   against 6.8 for "shared" and 8.8 for "wpb"); above that "wpb" (1 MP, 894 blocks: 10.1 against 10.9 for "shared")
#   up to T1_WPB_MAX_CB["lossy"], then "wpb8" (39 MP, 29,862 blocks: 69.8 against 91.7);
# - lossless, by coding passes: "shared" up to T1_SMEM_PASSES ("shared_opj" up to T1_SMEM_OPJ_MAX_CB blocks), "wpb"
#   up to T1_WPB_MAX_PASSES passes and T1_WPB_MAX_CB["lossless"] blocks (2 MP, 1,731 blocks and 25,086 passes: 45.1
#   against 48.5 for "wpb8"; a 16-bit image with 56,933 passes: 113.4 against 87.7, so "wpb8"; 4 MP, 3,228 blocks:
#   80.0 against 54.8; a 4 MP medical image with 3,336 blocks but only 39,453 passes, whole file: 81.6 against 57.3,
#   a development probe, which the pass limit alone sent to "wpb" in release 9), "wpb8" up to T1_WPB8_MAX_PASSES
#   (8 MP, 87,726 passes: 86.5 against 94.3 for "global"), then "global".
# Earlier notes on each kernel (step 5 numbers):
# - "shared": one thread per code-block, its arrays in shared memory: the lowest latency per block, but only about
#   seven blocks fit on a multiprocessor; best when the decode has few coding passes in all (T1_SMEM_PASSES);
#   "shared_opj" is the same kernel built from OpenJPEG's own pass copies (_t1_port.cuh, T1_OPENJPEG_COPIES): with
#   at most T1_SMEM_OPJ_MAX_CB blocks the instruction cache holds them and they are 11-14% faster (512 x 512 16-bit
#   images, 70 blocks); from about 100 blocks on the compact form is faster (1 MP lossy, 894 blocks: 10.6 against
#   15.2 ms);
# - "wpb": one code-block per warp (lane 0 decodes, its arrays contiguous in global memory; the warp clears them and
#   writes the output): no divergence between code-blocks and many warps in flight; best up to T1_WPB_MAX_CB
#   code-blocks (lossless 1 MP, 894 blocks: 26 ms against 40 for "wpb8"; lossy 16 MP, 12,348 blocks: 52 against 55);
# - "wpb8": the same with eight code-blocks per warp (groups of four lanes): more blocks in flight, little
#   divergence; best for lossy decodes above T1_WPB_MAX_CB["lossy"] (39 MP: 75 ms against 110 for "global") and for
#   lossless ones with at most T1_WPB8_MAX_PASSES coding passes in all (4 MP, 43,000 passes: 59 ms against 85 for
#   "global"; 8 MP, 87,726 passes: a tie);
# - "global": 32 code-blocks per warp, arrays interleaved across the lanes: the most blocks in flight; best for much
#   deep coding work (lossless decodes above T1_WPB8_MAX_PASSES: 16 MP RGB, 113 ms against 163 for "wpb8"; a 28 MP
#   16-bit image, 6,930 blocks and 257,124 passes: 173 against 363).
# EJ2K_T1_SMEM_PASSES, EJ2K_T1_SMEM_OPJ_MAX_CB, EJ2K_T1_SMEM_LOSSY_MAX_CB, EJ2K_T1_WPB_MAX_CB (lossy),
# EJ2K_T1_WPB_LOSSLESS_MAX_CB, EJ2K_T1_WPB_MAX_PASSES and EJ2K_T1_WPB8_MAX_PASSES pin the thresholds
# (0 = never that kernel).
T1_SMEM_PASSES = _env.num("EJ2K_T1_SMEM_PASSES", 3000, int, 0)
T1_SMEM_OPJ_MAX_CB = _env.num("EJ2K_T1_SMEM_OPJ_MAX_CB", 72, int, 0)
T1_SMEM_LOSSY_MAX_CB = _env.num("EJ2K_T1_SMEM_LOSSY_MAX_CB", 600, int, 0)
T1_WPB_MAX_CB = {"lossy": _env.num("EJ2K_T1_WPB_MAX_CB", 16000, int, 0),
                 "lossless": _env.num("EJ2K_T1_WPB_LOSSLESS_MAX_CB", 2400, int, 0)}
T1_WPB_MAX_PASSES = {"lossless": _env.num("EJ2K_T1_WPB_MAX_PASSES", 40000, int, 0)}
T1_WPB8_MAX_PASSES = {"lossless": _env.num("EJ2K_T1_WPB8_MAX_PASSES", 100000, int, 0)}
# Lossless route limits added in step 14 (bench/results/HISTORY.md, step 14: probe 16, 47 lossless files on wpb / wpb8 /
# global, and probe 17, their per-block pass counts). The 8-per-warp kernel also wins above 100,000 passes while there
# are few code-blocks (2,740-2,836 blocks at 102-104 thousand passes: 18-26% faster than global; every file where global
# won had 6,930 blocks or more). And a decode whose blocks are partly empty (no coding passes) keeps the one-per-warp
# kernel a little longer: the 16-bit "artificial" image (1,538 blocks, 17% empty, 49,334 passes) took 78 ms there
# against 90 on wpb8, while images of 1,538 blocks with none empty were 14-21% faster on wpb8.
T1_WPB8_LOSSLESS_MAX_CB = _env.num("EJ2K_T1_WPB8_LOSSLESS_MAX_CB", 3200, int, 0)
T1_WPB_SPARSE_MAX_PASSES = _env.num("EJ2K_T1_WPB_SPARSE_MAX_PASSES", 60000, int, 0)
T1_WPB_SPARSE_MAX_CB = _env.num("EJ2K_T1_WPB_SPARSE_MAX_CB", 1300, int, 0)
# The head of a lossy "wpb" decode (step 11): at 1-8 MP the kernel waits on its longest code-blocks (one lane decodes
# each, slowed by the other warps on its multiprocessor; the same block takes about 1.5x as long as on the
# shared-memory kernel). When the largest code-block holds at least T1_SPLIT_TAIL times the compressed bytes per warp
# slot (all bytes / T1_WPB_SLOTS), the T1_SPLIT_HEAD blocks with the most compressed bytes are decoded by the
# shared-memory kernel, OpenJPEG-copies build, on a second stream that starts first, while "wpb" decodes the others;
# the current stream waits for both. Which kernel decodes a block changes nothing in its samples. Measured whole-file
# over 35 lossy "wpb" files (bench/results/HISTORY.md, step 11): every file at 3.1 or more gained
# (1 MP 12.8 -> 11.1 ms, 4 MP 23.7 -> 20.7, 8 MP 37.2 -> 34.8, medical images 17-32%), every file at 2.7 or less did
# not (16 MP at 1.7: +0.3%; uniform high-rate 4 MP images at 1.0-2.3: +3.5 to +6%; the GPU is busy without the head).
# 8 blocks up to T1_SPLIT_SMALL_CB code-blocks, 4 above (split_probe2). Only when the route was chosen automatically
# and Tier-2 ran on the CPU (which gives the bytes per block).
# decode_batch: files with at least this many code-blocks are decoded on their own (0: every file merged)
BATCH_ALONE_CB = _env.num("EJ2K_BATCH_ALONE_CB", 16000, int, 0)
T1_SPLIT_TAIL = _env.num("EJ2K_T1_SPLIT_TAIL", 3.0, float, 0.0)
T1_SPLIT_SMALL_CB = 2000
T1_SPLIT_HEAD = _env.num("EJ2K_T1_SPLIT_HEAD", None, int, 0)     # None = 8 or 4 as above; a number pins it; 0 = never
T1_WPB_SLOTS = 15 * 64                       # warps of the "wpb" and "wpb8" kernels
T1_CPW = {"wpb": 1, "wpb8": 8}               # code-blocks per warp (compiled into each kernel)
T1_ROUTES = ("shared", "shared_opj", "wpb", "wpb8", "global")
# the 9/7 column pass (same operations in the same order, same samples): "tiled" (shared-memory tiles; the result stays in the second buffer, which the next level's
# rows and the finish read, when every tile component allows it), "copy" (tiles, copied back after every level) or
# "lines" (one thread per column)
DWT97_COLS = {"lines": "lines", "copy": "copy"}.get(os.environ.get("EJ2K_DWT97_COLS", "tiled").lower(), "tiled")


class _Marks:
    """Profile mode only: synchronise the device at each mark and record wall time per section."""

    def __init__(self):
        self.on = PROFILE is not None
        self.t = []

    def mark(self, name):
        if self.on:
            import time
            import cupy as cp
            cp.cuda.Device().synchronize()
            self.t.append((name, time.perf_counter()))

    def done(self):
        if not self.on:
            return
        for (n0, t0), (n1, t1) in zip(self.t, self.t[1:]):
            PROFILE.setdefault(n1, []).append(t1 - t0)


def is_gpu_error(e) -> bool:
    """Out of GPU memory or a CUDA error from CuPy: not a fault of the file; it goes to OpenJPEG."""
    mod = type(e).__module__ or ""
    return mod.startswith(("cupy", "cupy_backends")) or "OutOfMemory" in type(e).__name__


class GpuFault(Exception):
    """A GPU error during a decode (out of memory, a CUDA error); the file is decoded by OpenJPEG instead."""


class GpuDeclined(Exception):
    """The GPU decode ran but met something OpenJPEG treats specially; the file goes to OpenJPEG."""


@dataclass
class GpuImage:
    components: list           # CuPy int32 arrays (h, w), one per component, OpenJPEG's sample values
    info: list                 # per component: dx, dy, x0, y0, w, h, prec, sgnd
    x0: int
    y0: int
    x1: int
    y1: int
    color_space: int = 0
    warnings: list = field(default_factory=list)


_mod = None
_mod_lock = threading.Lock()
_pinned = threading.local()
# The arithmetic check's verdict (_arith.py), set once per process before the first GPU decode: False sends 9/7
# (lossy) files to OpenJPEG; None (not run, e.g. EJ2K_SELFCHECK=0) and True leave them on the GPU.
ARITH_OK = None
# Tests only (tests/test_tiny.py): callables applied at points of a decode; never set in use.
#   "halfstep": f(device float32 array of 0.5 * step per code-block) -> array used instead
#   "before_dwt", "before_finish": f(buffer, geometry) on the int32 buffer of samples / float bits, in place
_INJECT = None
GATHER_KEEP_MB = _env.num("EJ2K_GATHER_KEEP_MB", 256, int, 0)


def _pinned_bytes(n):
    """A page-locked host buffer of at least n bytes, kept per thread and reused (no page faults on reuse, and
    host-to-GPU copies from it run at the link's full rate). The copy out of it is synchronous, so reuse is safe."""
    import cupy as cp
    buf = getattr(_pinned, "buf", None)
    if buf is None or buf.size < n:
        cap = max(n, 1 << 20)
        cap = 1 << (cap - 1).bit_length()
        mem = cp.cuda.alloc_pinned_memory(cap)
        buf = np.frombuffer(mem, dtype=np.uint8, count=cap)
        if cap > GATHER_KEEP_MB << 20:             # a one-off: not kept for the thread's later decodes
            return buf[:n]
        _pinned.buf, _pinned.mem = buf, mem
    return buf[:n]


def release_pinned_gather():
    """Drop this thread's kept page-locked gather buffer (clear_caches)."""
    _pinned.buf = _pinned.mem = None


# Host copies of decoded images (decode(to_host=True)): page-locked NumPy arrays lent from a small pool of our own. A
# download into page-locked memory runs at the link's rate; .get() into fresh pageable memory pays a page fault per
# 4 KiB (GTX 1070 on PCIe x8: 6.0 GB/s against 2.4, 12-117 MB, a development probe). Block sizes are rounded up to four
# per octave (at most 25% more) so images of similar size reuse them. Arrays the caller still holds count against
# PIN_LIVE_MB; blocks their arrays have released are kept for reuse up to PIN_CACHE_MB and freed beyond it. Above the
# live limit, or when page-locked memory runs out, the copy falls back to .get(). A first copy into a new block costs
# about what .get() does (the block is allocated then; 25.1 against 20.7 ms at 48 MB); reuse is the gain.
def _ram_mb():
    try:
        if os.name == "nt":
            import ctypes

            class _MS(ctypes.Structure):
                _fields_ = [("len", ctypes.c_ulong), ("load", ctypes.c_ulong), ("total", ctypes.c_ulonglong),
                            ("avail", ctypes.c_ulonglong), ("tpf", ctypes.c_ulonglong), ("apf", ctypes.c_ulonglong),
                            ("tv", ctypes.c_ulonglong), ("av", ctypes.c_ulonglong), ("aev", ctypes.c_ulonglong)]
            m = _MS()
            m.len = ctypes.sizeof(_MS)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m)):
                return int(m.total >> 20)
            return None
        return int(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") >> 20)
    except (OSError, ValueError, AttributeError):
        return None


RAM_MB = _ram_mb()
PIN_MODE = "off" if os.environ.get("EJ2K_PINNED", "auto").lower() == "off" else "auto"
PIN_LIVE_MB = _env.num("EJ2K_PINNED_MAX_MB", max(256, (RAM_MB or 8192) // 4), int, 0)
PIN_CACHE_MB = _env.num("EJ2K_PINNED_CACHE_MB", max(128, min(2048, (RAM_MB or 8192) // 16)), int, 0)
_pin_lock = threading.RLock()                 # (a finalizer may run in a GC while it is held)
_pin_free = {}                                   # block size -> released PinnedMemory blocks
_pin_state = {"live": 0, "cached": 0, "fallbacks": 0}


def _pin_size(n):
    """Block size for n bytes: 64 KiB steps up to 1 MiB, then four sizes per octave."""
    if n <= 1 << 20:
        return max(1 << 16, (n + 0xFFFF) & ~0xFFFF)
    step = 1 << ((n - 1).bit_length() - 3)
    return -(-n // step) * step


class _PinnedBlock:
    """The .base of one host array: lends it a page-locked block, which goes back to the pool when the array goes."""

    def __init__(self, ptr, shape, dtype):
        self.__array_interface__ = {"shape": tuple(int(s) for s in shape), "typestr": np.dtype(dtype).str,
                                    "data": (ptr, False), "version": 3}


def _pin_return(mem, size):
    with _pin_lock:
        _pin_state["live"] -= size
        if _pin_state["cached"] + size <= PIN_CACHE_MB << 20:
            _pin_free.setdefault(size, []).append(mem)
            _pin_state["cached"] += size
            return
    del mem                                      # beyond the cache: freed with this last reference


def _pin_drain():
    """Take every pooled page-locked block out of the pool and return them (their memory goes when the list does).
    The collector is paused meanwhile: a finalizer that returns a block to the pool (_pin_return) must not add to
    the dictionary while it is read."""
    import gc
    with _pin_lock:
        was = gc.isenabled()
        gc.disable()
        try:
            dropped = [m for ms in list(_pin_free.values()) for m in ms]
            _pin_free.clear()
            _pin_state["cached"] = 0
        finally:
            if was:
                gc.enable()
    return dropped


def _pinned_empty(shape, dtype):
    """A NumPy array in a page-locked block from the pool, or None (live limit reached, or no page-locked memory)."""
    import cupy as cp
    size = _pin_size(max(1, int(np.prod(shape)) * np.dtype(dtype).itemsize))
    mem = None
    with _pin_lock:
        if _pin_state["live"] + size > PIN_LIVE_MB << 20:
            return None
        if _pin_free.get(size):
            mem = _pin_free[size].pop()
            _pin_state["cached"] -= size
        _pin_state["live"] += size
    for attempt in (0, 1):
        if mem is not None:
            break
        try:
            mem = cp.cuda.PinnedMemory(size)
        except (cp.cuda.runtime.CUDARuntimeError, MemoryError):
            if attempt:
                with _pin_lock:
                    _pin_state["live"] -= size
                return None
            del_ = _pin_drain()                  # free the released blocks and try once more
            del del_
    owner = _PinnedBlock(mem.ptr, shape, dtype)
    weakref.finalize(owner, _pin_return, mem, size).atexit = False
    return np.asarray(owner)


def to_host(arrays):
    """NumPy copies of CuPy arrays, in page-locked arrays from the pool (every copy queued on the current stream, one
    wait), or .get() when the pool declines or EJ2K_PINNED=off. Arrays that are already NumPy pass through."""
    import cupy as cp
    out, queued = [], False
    try:
        for c in arrays:
            if not hasattr(c, "get"):
                out.append(c)
                continue
            h = _pinned_empty(c.shape, c.dtype) if PIN_MODE != "off" and c.flags.c_contiguous else None
            if h is None:
                if PIN_MODE != "off":
                    with _pin_lock:
                        _pin_state["fallbacks"] += 1
                out.append(c.get())
            else:
                c.get(out=h, blocking=False)
                queued = True
                out.append(h)
    except BaseException:
        if queued:                               # copies already queued into pooled blocks finish before they go back
            try:
                cp.cuda.get_current_stream().synchronize()
            except Exception:                    # noqa: BLE001
                pass
        raise
    if queued:
        cp.cuda.get_current_stream().synchronize()
    return out


def pinned_report():
    with _pin_lock:
        st = dict(_pin_state)
    return {"mode": ("plain .get()" if PIN_MODE == "off" else "page-locked arrays from a pool"),
            "live_limit_mb": PIN_LIVE_MB, "cache_limit_mb": PIN_CACHE_MB, "ram_mb": RAM_MB,
            "live_mb": round(st["live"] / (1 << 20), 1), "cached_mb": round(st["cached"] / (1 << 20), 1),
            "fallbacks": st["fallbacks"]}


def _module():
    global _mod
    with _mod_lock:
        if _mod is None:
            import cupy as cp
            here = os.path.dirname(os.path.abspath(__file__))
            with open(os.path.join(here, "_kernels.cu")) as f:
                src = f.read()
            with open(os.path.join(here, "_t1_port.cuh")) as f:
                port = f.read()
            with open(os.path.join(here, "_t2_core.h")) as f:
                t2core = f.read()
            # the T1 unit, twice: 32-bit and 16-bit coefficient storage, each in its own namespace
            i, j = src.index("// @@T1_UNIT_BEGIN"), src.index("// @@T1_UNIT_END")
            unit = src[i:j].replace('#include "_t1_port.cuh"', port)
            def inst(ns, dtype, lanes, block, minb, kname, smem, extra=(), defs=()):
                return (f"#define T1_DATA_T {dtype}\n#define T1_LANES {lanes}\n#define T1_BLOCK_U {block}\n"
                        f"#define T1_MINBLOCKS_U {minb}\n" + ("#define T1_SMEM 1\n" if smem else "") +
                        "".join(f"#define {m} 1\n" for m in extra) + "".join(f"#define {m} {v}\n" for m, v in defs) +
                        f"namespace {ns} {{\n" + unit.replace(" t1_decode(", f" {kname}(") + "}\n"
                        "#undef T1_DATA_T\n#undef T1_LANES\n#undef T1_BLOCK_U\n#undef T1_MINBLOCKS_U\n"
                        + ("#undef T1_SMEM\n" if smem else "") + "".join(f"#undef {m}\n" for m in extra)
                        + "".join(f"#undef {m}\n" for m, _ in defs))
            src = (src[:i] + inst("t1w", "OPJ_INT32", 32, "T1_BLOCK", "T1_MINBLOCKS", "t1_decode", False)
                   + inst("t1p", "OPJ_INT32", 1, "T1_BLOCK", "T1_MINBLOCKS", "t1_decode_wpb", False, ("T1_WPB",),
                          (("T1_CPW", T1_CPW["wpb"]),))
                   + inst("t1p8", "OPJ_INT32", 1, "T1_BLOCK", "T1_MINBLOCKS", "t1_decode_wpb8", False, ("T1_WPB",),
                          (("T1_CPW", T1_CPW["wpb8"]),))
                   + inst("t1s", "OPJ_INT32", 1, 1, 4, "t1_decode_smem", True)
                   + inst("t1s16", "OPJ_INT16", 1, 1, 6, "t1_decode_smem16", True)
                   + inst("t1so", "OPJ_INT32", 1, 1, 4, "t1_decode_smem_opj", True, ("T1_OPENJPEG_COPIES",))
                   + inst("t1so16", "OPJ_INT16", 1, 1, 6, "t1_decode_smem16_opj", True, ("T1_OPENJPEG_COPIES",))
                   + src[j:])
            tag = '#include "_t2_core.h"'
            k = src.index(tag)
            src = src[:k] + t2core + src[k + len(tag):].replace(tag, "")
            # _arith.NVRTC_OPTIONS: --fmad=false (no multiply-add contraction; the 9/7 also uses explicit
            # __fadd_rn/__fmul_rn), --ftz=false (subnormals kept, as in OpenJPEG), IEEE division and square root;
            # compiled by _arith.compile_module, as CuPy's RawModule would append -ftz=true (0.1.3 and earlier did).
            # Extra options for tuning only: any that would change float arithmetic are dropped.
            extra = [o for o in os.environ.get("EJ2K_NVRTC_OPTS", "").split()
                     if o and not o.lstrip("-").startswith(("fmad", "use_fast_math", "ftz", "prec-div", "prec-sqrt"))]
            opts = _arith.NVRTC_OPTIONS[:1] + tuple(extra) + _arith.NVRTC_OPTIONS[1:]
            _mod = _arith.compile_module(src, opts)
        return _mod


def support_check(jp, cs):
    """Everything the GPU path does not reproduce: raise Unsupported with the reason."""
    if jp is not None:
        if jp.pclr or jp.cmap:
            raise Unsupported("JP2 palette (pclr/cmap): OpenJPEG expands it")
        if jp.cdef is not None:
            raise Unsupported("JP2 channel definition (cdef)")
        if jp.ihdr is not None:
            h, w, nc = jp.ihdr[:3]
            if (w, h, nc) != (cs.xsiz - cs.x0, cs.ysiz - cs.y0, cs.ncomp):
                raise Unsupported("JP2 header and codestream disagree on the size")
    if cs.has_ppm:
        raise Unsupported("packed packet headers (PPM)")
    if cs.rsiz & 0x4000 or cs.rsiz & 0x8000:
        raise Unsupported("Part 2 / Part 15 capabilities in Rsiz")
    if any(p > 31 for p in cs.prec):
        raise Unsupported("component precision over 31 bits")
    if not cs.has_eoc:
        raise Unsupported("no EOC marker (truncated file?)")
    ntiles = cs.ntiles_x * cs.ntiles_y
    if len(cs.tiles) != ntiles:
        raise Unsupported(f"{ntiles - len(cs.tiles)} tiles without data")
    parts = {}
    for tp in cs.parts:
        parts.setdefault(tp.tile, []).append(tp)
        if tp.ppt:
            raise Unsupported("packed packet headers (PPT)")
    for t, tc in cs.tiles.items():
        tpl = parts[t]
        if any(tp.num_parts not in (0, len(tpl)) for tp in tpl):
            raise Unsupported("tile-part count differs from TNsot")
        if tc.poc:
            raise Unsupported("progression order change (POC)")
        for c, st in enumerate(tc.comps):
            if st.cblk_style & 0xC0:
                raise Unsupported("HTJ2K code-blocks")
            if st.transform == 0 and ARITH_OK is False:
                raise Unsupported("9/7: the arithmetic check failed with this GPU, driver and compiler "
                                  "(device_report()['arithmetic_check'])")
            q = tc.quants[c]
            if q.style != 1 and len(q.steps) < 3 * (st.numres - 1) + 1:
                raise Unsupported("fewer quantization exponents than bands")
            if st.numres > 33:
                raise Unsupported("more than 32 decomposition levels")
        if tc.mct:
            if cs.ncomp < 3:
                raise Unsupported("MCT with fewer than 3 components (OpenJPEG warns)")
            if len({(cs.dx[i], cs.dy[i]) for i in range(3)}) != 1:
                raise Unsupported("MCT on components of different sizes (OpenJPEG warns and skips it)")
            if len({tc.comps[i].transform for i in range(3)}) != 1:
                raise Unsupported("MCT over components with different wavelets")
            if len({tc.comps[i].numres for i in range(3)}) != 1:
                raise Unsupported("MCT over components with different resolution counts (OpenJPEG fails the tile)")
    # last, after every other reason and before any table is built: the GPU layout is built per tile, component,
    # resolution and band in Python, so a few header bytes claiming thousands of components cost tens of seconds there
    # (49,245 bytes, 16,384 components: about 40 s) before the file reached OpenJPEG anyway
    if cs.ncomp > MAX_COMPONENTS or cs.ncomp * ntiles > MAX_TILE_COMPONENTS:
        raise Unsupported(f"{cs.ncomp} components x {ntiles} tile(s): more than the GPU path takes "
                          f"({MAX_COMPONENTS} components, {MAX_TILE_COMPONENTS} tile-components)")


# Real files have far fewer: the test corpus's most is 257 components (a conformance file) and, among files the GPU
# path decodes, 5,772 tile-components or fewer.
MAX_COMPONENTS = 512
MAX_TILE_COMPONENTS = 16384


def _tgt_nodes(cw, ch):
    n = np.zeros_like(cw)
    w, h = cw.copy(), ch.copy()
    live = (w * h) > 0
    while live.any():
        n += np.where(live, w * h, 0)
        live = live & ((w * h) > 1)
        w, h = (w + 1) // 2, (h + 1) // 2
    return n


@dataclass
class Prep:
    """Everything the GPU pipeline needs for one image (or, merged, for a batch): host tables only."""
    n_images: int
    tile_off: np.ndarray          # int64, into host_tiledata
    tile_len: np.ndarray
    tile_pk0: np.ndarray
    tile_npk: np.ndarray
    tile_tc0: np.ndarray
    tile_sop: np.ndarray
    tile_eph: np.ndarray
    tile_mct: np.ndarray
    pk: np.ndarray                # (n, 4) int32: component (within the tile), resolution, precinct, layer
    host_tiledata: np.ndarray     # uint8
    g: object                     # Geometry (tc, res, band, prc, cb dicts) with indices global to this Prep
    tc_res0: np.ndarray
    prc_node0: np.ndarray
    nnodes: int
    halfstep: np.ndarray          # float32 per code-block
    comp: dict                    # per (global) component: x0, y0, w, h, dc, vmin, vmax, prec, sgnd, dx, dy, image
    max_layers: int
    maxmb: int
    samples: int
    image_ncomp: list             # components per image (to split the outputs)
    image_box: list               # (x0, y0, x1, y1) per image


_layout_cache = {}
_layout_lock = threading.Lock()
LAYOUT_CACHE_SIZE = 64
LAYOUT_CACHE_MB = _env.num("EJ2K_LAYOUT_CACHE_MB", 512, int, 0)    # host tables plus the GPU tables kept with them


def _layout_bytes(lay):
    """Bytes a cached layout holds: its host arrays and the device tables uploaded with its geometry."""
    if not isinstance(lay, dict):
        return 0
    n = 0
    seen = set()

    def add(v):
        nonlocal n
        if id(v) in seen:
            return
        seen.add(id(v))
        if hasattr(v, "nbytes"):
            n += int(v.nbytes)
        elif isinstance(v, (list, tuple)):
            for x in v:
                add(x)
        elif isinstance(v, dict):
            for x in list(v.values()):           # (another thread may add to a cache dict: a snapshot)
                add(x)
    for v in list(lay.values()):
        add(v)
    g = lay.get("g")
    if g is not None:
        for part in ("tc", "res", "band", "prc", "cb"):
            add(getattr(g, part, None))
        add(g.__dict__.get("_hostcache"))
        add(g.__dict__.get("_devcache"))
    return n


def clear_caches():
    """Forget every cached layout (host and GPU tables), this thread's page-locked gather buffer and the pooled
    page-locked host blocks no array holds, then hand CuPy's cached device blocks back."""
    with _layout_lock:
        _layout_cache.clear()
    release_pinned_gather()
    dropped = _pin_drain()
    del dropped
    try:
        import cupy as cp
        cp.get_default_memory_pool().free_all_blocks()
        cp.get_default_pinned_memory_pool().free_all_blocks()
    except Exception:                       # noqa: BLE001  (no CuPy or no device: nothing held there)
        pass


def drop_device_tables():
    """Release the GPU tables kept with cached layouts (they are uploaded again when a layout is next used). A decode
    running in another thread keeps the tables it reads until it returns (_run), so this frees only what no running
    decode holds."""
    with _layout_lock:
        for lay in _layout_cache.values():
            g = lay.get("g") if isinstance(lay, dict) else None
            if g is not None:
                g.__dict__.pop("_devcache", None)


def _layout_key(cs):
    """Everything the geometry, packet order, step sizes and component tables depend on; not the coded data."""
    siz = (cs.xsiz, cs.ysiz, cs.x0, cs.y0, cs.tw_size, cs.th_size, cs.tx0, cs.ty0, cs.ncomp, tuple(cs.prec),
           tuple(cs.sgnd), tuple(cs.dx), tuple(cs.dy))
    tiles = []
    for t in range(cs.ntiles_x * cs.ntiles_y):
        tc = cs.tiles[t]
        tiles.append((tc.progression, tc.layers, tc.mct, tc.sop, tc.eph, tuple(tc.roishift), tuple(tc.poc),
                      tuple((st.numres, st.cblkw_exp, st.cblkh_exp, st.cblk_style, st.transform, tuple(st.precincts))
                            for st in tc.comps),
                      tuple((q.style, q.guard_bits, tuple(q.steps)) for q in tc.quants)))
    return siz, tuple(tiles)


def _layout(cs):
    """(geometry, packet orders, ...) for this layout, built once and kept for later files with the same layout
    (a batch of images of one size and one coding setting builds it once). The arrays are never modified."""
    key = _layout_key(cs)
    with _layout_lock:
        hit = _layout_cache.get(key)
        if hit is not None:
            _layout_cache[key] = _layout_cache.pop(key)          # most recently used last
            return hit
    lay = _build_layout(cs)
    with _layout_lock:
        _layout_cache[key] = lay
        while len(_layout_cache) > LAYOUT_CACHE_SIZE:
            _layout_cache.pop(next(iter(_layout_cache)))
        while len(_layout_cache) > 1 and sum(_layout_bytes(v) for v in _layout_cache.values()) > LAYOUT_CACHE_MB << 20:
            _layout_cache.pop(next(iter(_layout_cache)))     # least recently used first, never the new one
    return lay


def prepare(data: bytes) -> Prep:
    """Parse one file and build its tables (host only). Raises Unsupported / CodestreamError to decline."""
    data = bytes(data)
    jp, cs = csp.parse(data)
    support_check(jp, cs)
    lay = _layout(cs)
    if isinstance(lay, Exception):              # a new object each time: raising the cached one again would grow its
        raise type(lay)(*lay.args)              # traceback, which holds every declined file's frames and bytes
    g = lay["g"]
    ntiles = cs.ntiles_x * cs.ntiles_y
    parts = {}
    for tp in cs.parts:
        parts.setdefault(tp.tile, []).append(tp)
    # tile data: a tile with one tile-part is read in place from the codestream; the parts of a tile with several
    # are joined after it (OpenJPEG concatenates a tile's parts before Tier-2)
    tile_off, tile_len, extra = [], [], []
    extra_len = 0
    cs_len = len(cs.data)
    for t in range(ntiles):
        tps = parts[t]
        if len(tps) == 1:
            tile_off.append(tps[0].data_start)
            tile_len.append(tps[0].data_end - tps[0].data_start)
        else:
            body = b"".join(bytes(cs.data[tp.data_start:tp.data_end]) for tp in tps)
            tile_off.append(cs_len + extra_len)
            tile_len.append(len(body))
            extra.append(body)
            extra_len += len(body)
    if extra:
        host_tiledata = np.concatenate([np.frombuffer(cs.data, dtype=np.uint8),
                                        np.frombuffer(b"".join(extra), dtype=np.uint8)])
    else:
        host_tiledata = np.frombuffer(cs.data, dtype=np.uint8)
    return Prep(
        n_images=1, tile_off=np.array(tile_off, np.int64), tile_len=np.array(tile_len, np.int64),
        tile_pk0=lay["tile_pk0"], tile_npk=lay["tile_npk"], tile_tc0=lay["tile_tc0"], tile_sop=lay["tile_sop"],
        tile_eph=lay["tile_eph"], tile_mct=lay["tile_mct"], pk=lay["pk"], host_tiledata=host_tiledata, g=g,
        tc_res0=lay["tc_res0"], prc_node0=lay["prc_node0"], nnodes=lay["nnodes"], halfstep=lay["halfstep"],
        comp=lay["comp"], max_layers=lay["max_layers"], maxmb=lay["maxmb"], samples=lay["samples"],
        image_ncomp=[cs.ncomp], image_box=[(cs.x0, cs.y0, cs.xsiz, cs.ysiz)])


# Size limits, checked from the header before any table is built (_count_bound counts exactly what _geometry.build
# would make). Above them a file goes to OpenJPEG: its tables would take gigabytes of host memory and seconds of
# Python. The largest benchmark file has 1.42 million code-blocks (a Sentinel-2 true-colour image).
CODEBLOCKS_MAX = _env.num("EJ2K_CODEBLOCKS_MAX", 1 << 23, int, 1, 1 << 25)
PACKETS_MAX = _env.num("EJ2K_PACKETS_MAX", 1 << 22, int, 1, 1 << 24)
POS_PACKETS_MAX = _env.num("EJ2K_POS_PACKETS_MAX", 1 << 21, int, 1)
POS_WALK_MAX = _env.num("EJ2K_POS_WALK_MAX", 1 << 22, int, 1)   # visit() calls of the Python position walk


def _cdp2(a, n):
    return -(-a >> n)                       # ceil(a / 2^n), as opj_int_ceildivpow2


def _cb_along(cg, ge, ce, pw, b0, b1):
    """Code-blocks along one axis, summed over the pw precincts of one band, as _geometry.build makes them: precinct
    i spans [cg + i * 2^ge, + 2^ge), its part of the band [b0, b1) is cut into 2^ce cells (an empty but unaligned part
    still gets one, as in OpenJPEG). Only the two edge precincts can differ from 2^(ge - ce): O(1)."""
    if pw <= 0:
        return 0
    P, C = 1 << ge, 1 << ce

    def one(i):
        c0 = cg + i * P
        p0, p1 = max(c0, b0), min(c0 + P, b1)
        return max(_cdp2(p1, ce) - (p0 >> ce), 0)
    i0 = max(0, (b0 - cg) // P)
    i1 = min(pw - 1, -(-(b1 - cg) // P) - 1)
    if i1 < i0:
        return 0
    if i1 == i0:
        return one(i0)
    return one(i0) + one(i1) + (i1 - i0 - 1) * (P // C)


def _axis_counts(t0, t1, numres, cbexp, pexps):
    """One tile component along one axis ([t0, t1) in the component's samples): per resolution, (precincts along the
    axis, {band kind: code-blocks along the axis}); kind 0 is low-pass along this axis, 1 high-pass."""
    out = []
    for r in range(numres):
        lv = numres - 1 - r
        r0, r1 = _cdp2(t0, lv), _cdp2(t1, lv)
        pd = pexps[r]
        tl = (r0 >> pd) << pd
        pw = 0 if r0 == r1 else ((_cdp2(r1, pd) << pd) - tl) >> pd
        if r == 0:
            cg, ge = tl, pd
            kinds = {0: (r0, r1)}
        else:
            cg, ge = _cdp2(tl, 1), max(pd - 1, 0)
            kinds = {k: (_cdp2(t0 - (k << lv), lv + 1), _cdp2(t1 - (k << lv), lv + 1)) for k in (0, 1)}
        ce = min(cbexp, ge)
        out.append((pw, {k: _cb_along(cg, ge, ce, pw, b0, b1) for k, (b0, b1) in kinds.items()}))
    return out


def _count_bound(cs):
    """The code-blocks and packets of a codestream, counted from its header's scalars only (no per-precinct table),
    exactly as _geometry.build would make them: both counts are sums of products of an x part and a y part, so the
    tiles that share a component's coding are summed per tile column and per tile row. Returns (code-blocks, packets,
    packets of the tiles in a position-driven progression: RPCL, PCRL, CPRL)."""
    ntx, nty = cs.ntiles_x, cs.ntiles_y
    groups = {}
    for t, tc in cs.tiles.items():
        for c, st in enumerate(tc.comps):
            prec = tuple(tuple(st.precincts[r]) if r < len(st.precincts) else (15, 15) for r in range(st.numres))
            key = (c, st.numres, st.cblkw_exp, st.cblkh_exp, prec, tc.layers, tc.progression in (2, 3, 4))
            groups.setdefault(key, []).append(t)
    ncb = npk = npos = 0
    for (c, numres, cbw, cbh, prec, layers, pos), tiles in groups.items():
        xs, ys = {}, {}

        def ax(p):
            if p not in xs:
                lo = max(cs.tx0 + p * cs.tw_size, cs.x0)
                hi = min(cs.tx0 + (p + 1) * cs.tw_size, cs.xsiz)
                xs[p] = _axis_counts(-(-lo // cs.dx[c]), -(-hi // cs.dx[c]), numres, cbw, [e[0] for e in prec])
            return xs[p]

        def ay(q):
            if q not in ys:
                lo = max(cs.ty0 + q * cs.th_size, cs.y0)
                hi = min(cs.ty0 + (q + 1) * cs.th_size, cs.ysiz)
                ys[q] = _axis_counts(-(-lo // cs.dy[c]), -(-hi // cs.dy[c]), numres, cbh, [e[1] for e in prec])
            return ys[q]

        def tile_counts(X, Y):
            cb = prc = 0
            for r in range(numres):
                (pwx, cx), (phy, cy) = X[r], Y[r]
                prc += pwx * phy
                cb += cx[0] * cy[0] if r == 0 else cx[1] * cy[0] + cx[0] * cy[1] + cx[1] * cy[1]
            return cb, prc
        if len(tiles) == ntx * nty:                    # every tile: the sums over columns and rows multiply
            sx = [ax(p) for p in range(ntx)]
            sy = [ay(q) for q in range(nty)]
            cb = prc = 0
            for r in range(numres):
                pw = sum(X[r][0] for X in sx)
                ph = sum(Y[r][0] for Y in sy)
                prc += pw * ph
                kx = [sum(X[r][1].get(k, 0) for X in sx) for k in (0, 1)]
                ky = [sum(Y[r][1].get(k, 0) for Y in sy) for k in (0, 1)]
                cb += kx[0] * ky[0] if r == 0 else kx[1] * ky[0] + kx[0] * ky[1] + kx[1] * ky[1]
        else:
            cb = prc = 0
            for t in tiles:
                a, b = tile_counts(ax(t % ntx), ay(t // ntx))
                cb += a
                prc += b
        ncb += cb
        npk += prc * layers
        if pos:
            npos += prc * layers
    return ncb, npk, npos


def _build_layout(cs):
    try:
        return _build_layout_raise(cs)
    except (Unsupported, CodestreamError) as e:
        return e.with_traceback(None)              # cached too (without its frames): the same layout declines alike


def _build_layout_raise(cs):
    samples = sum((ceil(cs.xsiz, cs.dx[c]) - ceil(cs.x0, cs.dx[c])) * (ceil(cs.ysiz, cs.dy[c]) - ceil(cs.y0, cs.dy[c]))
                  for c in range(cs.ncomp))
    if samples > (1 << 31):
        raise Unsupported("more than 2^31 samples")
    ncb_max, npk_max, npk_pos = _count_bound(cs)
    if ncb_max > CODEBLOCKS_MAX:
        raise Unsupported(f"{ncb_max:,} code-blocks, more than {CODEBLOCKS_MAX:,}")
    if npk_max > PACKETS_MAX:
        raise Unsupported(f"{npk_max:,} packets, more than {PACKETS_MAX:,}")
    if npk_pos > POS_PACKETS_MAX:
        raise Unsupported(f"more than {POS_PACKETS_MAX:,} packets in a position-driven progression (up to "
                          f"{npk_pos:,}; its order is built in Python)")
    walk = _packets.walk_visits(cs)
    if walk > POS_WALK_MAX:
        raise Unsupported(f"a position-driven progression whose packet order takes {walk:,} steps to build (more "
                          f"than {POS_WALK_MAX:,}; it is built in Python)")
    g = _geometry.build(cs)
    if len(g.cb["tc"]) > CODEBLOCKS_MAX:                # (the count above is exact; kept as a guard)
        raise Unsupported(f"more than {CODEBLOCKS_MAX:,} code-blocks")
    if ((g.tc["x1"] - g.tc["x0"]) <= 0).any() or ((g.tc["y1"] - g.tc["y0"]) <= 0).any():
        # found by fuzzing: OpenJPEG fails to decode a tile whose component area is empty
        raise Unsupported("a tile component with no samples (OpenJPEG fails on such tiles)")
    g.tc["cidx"] = g.tc["comp"].copy()
    ntiles = cs.ntiles_x * cs.ntiles_y
    ntc = len(g.tc["tile"])
    nprc = len(g.prc["band"])
    prc_per_res = (g.res["pw"].astype(np.int64) * g.res["ph"].astype(np.int64))
    tile_of_res = g.tc["tile"][g.res["tc"]]
    layers_t = np.array([cs.tiles[t].layers for t in range(ntiles)], np.int64)
    if int((prc_per_res * layers_t[tile_of_res]).sum()) > PACKETS_MAX:
        raise Unsupported(f"more than {PACKETS_MAX:,} packets")
    max_prec_t = np.zeros(ntiles, np.int64)
    np.maximum.at(max_prec_t, tile_of_res, prc_per_res)
    max_res = max(cc.numres for tcod in cs.tiles.values() for cc in tcod.comps)
    if int(((layers_t + 1) * max_res * cs.ncomp * max_prec_t).max()) > 0xFFFFFFFF:
        raise CodestreamError("packet iterator too large (OpenJPEG fails, pi.c)")
    # rows of each tile and tile component, found once (packet_order would otherwise search per tile)
    g.tile_tcs = np.split(np.argsort(g.tc["tile"], kind="stable"),
                          np.cumsum(np.bincount(g.tc["tile"], minlength=ntiles))[:-1])
    g.tc_res = np.split(np.argsort(g.res["tc"], kind="stable"),
                        np.cumsum(np.bincount(g.res["tc"], minlength=len(g.tc["tile"])))[:-1])
    pk_list, tile_pk0, tile_npk = [], [], []
    npk = 0
    for t in range(ntiles):
        order = _packets.packet_order(cs, g, t)
        pk_list.append(order)
        tile_pk0.append(npk)
        tile_npk.append(len(order))
        npk += len(order)
    pk = np.concatenate(pk_list).astype(np.int32) if npk else np.zeros((0, 4), np.int32)
    node_n = _tgt_nodes(g.prc["cw"], g.prc["ch"])
    prc_node0 = np.concatenate([[0], np.cumsum(node_n)[:-1]]).astype(np.int64) if nprc else np.zeros(0, np.int64)
    nc = cs.ncomp
    cx0 = [ceil(cs.x0, cs.dx[c]) for c in range(nc)]
    cy0 = [ceil(cs.y0, cs.dy[c]) for c in range(nc)]
    comp = dict(
        x0=np.array(cx0, np.int64), y0=np.array(cy0, np.int64),
        w=np.array([ceil(cs.xsiz, cs.dx[c]) - cx0[c] for c in range(nc)], np.int64),
        h=np.array([ceil(cs.ysiz, cs.dy[c]) - cy0[c] for c in range(nc)], np.int64),
        dc=np.array([0 if cs.sgnd[c] else (1 << (cs.prec[c] - 1)) for c in range(nc)], np.int64),
        vmin=np.array([-(1 << (cs.prec[c] - 1)) if cs.sgnd[c] else 0 for c in range(nc)], np.int64),
        vmax=np.array([((1 << (cs.prec[c] - 1)) - 1) if cs.sgnd[c] else ((1 << cs.prec[c]) - 1) for c in range(nc)],
                      np.int64),
        prec=np.array(cs.prec, np.int64), sgnd=np.array(cs.sgnd, np.int64),
        dx=np.array(cs.dx, np.int64), dy=np.array(cs.dy, np.int64), image=np.zeros(nc, np.int64))
    return dict(
        g=g, tile_pk0=np.array(tile_pk0, np.int64), tile_npk=np.array(tile_npk, np.int64),
        tile_tc0=np.searchsorted(g.tc["tile"], np.arange(ntiles)).astype(np.int64),
        tile_sop=np.array([int(cs.tiles[t].sop) for t in range(ntiles)], np.int64),
        tile_eph=np.array([int(cs.tiles[t].eph) for t in range(ntiles)], np.int64),
        tile_mct=np.array([int(cs.tiles[t].mct) for t in range(ntiles)], np.int64),
        pk=pk, tc_res0=np.searchsorted(g.res["tc"], np.arange(ntc)).astype(np.int64), prc_node0=prc_node0,
        nnodes=int(node_n.sum()) + 1, halfstep=halfstep_cb(g, cs), comp=comp,
        max_layers=max(t.layers for t in cs.tiles.values()),
        maxmb=int(g.band["numbps"].max()) + 2 if len(g.band["numbps"]) else 2, samples=int(samples))


def merge(preps):
    """One Prep for several images: every index offset so that the tables stay consistent."""
    if len(preps) == 1:
        return preps[0]
    cat = lambda xs: np.concatenate(xs)                                            # noqa: E731
    out = {}
    base = dict(tile=0, tc=0, res=0, band=0, prc=0, cb=0, node=0, pk=0, data=0, comp=0, offset=0)
    parts = {k: [] for k in ("tile_off", "tile_len", "tile_pk0", "tile_npk", "tile_tc0", "tile_sop", "tile_eph",
                             "tile_mct", "pk", "data", "tc_res0", "prc_node0", "halfstep")}
    G = {p: {} for p in ("tc", "res", "band", "prc", "cb")}
    comp = {}
    for i, p in enumerate(preps):
        g = p.g
        parts["tile_off"].append(p.tile_off + base["data"])
        parts["tile_len"].append(p.tile_len)
        parts["tile_pk0"].append(p.tile_pk0 + base["pk"])
        parts["tile_npk"].append(p.tile_npk)
        parts["tile_tc0"].append(p.tile_tc0 + base["tc"])
        for k in ("tile_sop", "tile_eph", "tile_mct"):
            parts[k].append(getattr(p, k))
        parts["pk"].append(p.pk)
        parts["data"].append(p.host_tiledata)
        parts["tc_res0"].append(p.tc_res0 + base["res"])
        parts["prc_node0"].append(p.prc_node0 + base["node"])
        parts["halfstep"].append(p.halfstep)
        shift = {"tc": {"tile": "tile", "comp": "comp", "offset": "offset"},
                 "res": {"tc": "tc", "band0": "band"},
                 "band": {"tc": "tc", "prc0": "prc"},
                 "prc": {"band": "band", "cb0": "cb"},
                 "cb": {"tc": "tc", "band": "band", "prc": "prc"}}
        for part, d in (("tc", g.tc), ("res", g.res), ("band", g.band), ("prc", g.prc), ("cb", g.cb)):
            for k, v in d.items():
                v = np.asarray(v)
                if k in shift[part]:
                    v = v + base[shift[part][k]]
                G[part].setdefault(k, []).append(v)
        for k, v in p.comp.items():
            comp.setdefault(k, []).append(v + (i if k == "image" else 0))
        base["tile"] += len(p.tile_off)
        base["tc"] += len(g.tc["tile"])
        base["res"] += len(g.res["tc"])
        base["band"] += len(g.band["tc"])
        base["prc"] += len(g.prc["band"])
        base["cb"] += len(g.cb["tc"])
        base["node"] += p.nnodes
        base["pk"] += len(p.pk)
        base["data"] += len(p.host_tiledata)
        base["comp"] += len(p.comp["x0"])
        base["offset"] += int(g.out_size)
    geom = _geometry.Geometry(**{k: {kk: cat(vv) for kk, vv in G[k].items()} for k in G},
                              out_size=base["offset"], steps=[])
    return Prep(
        n_images=sum(p.n_images for p in preps), tile_off=cat(parts["tile_off"]), tile_len=cat(parts["tile_len"]),
        tile_pk0=cat(parts["tile_pk0"]), tile_npk=cat(parts["tile_npk"]), tile_tc0=cat(parts["tile_tc0"]),
        tile_sop=cat(parts["tile_sop"]), tile_eph=cat(parts["tile_eph"]), tile_mct=cat(parts["tile_mct"]),
        pk=np.concatenate(parts["pk"]) if parts["pk"] else np.zeros((0, 4), np.int32),
        host_tiledata=cat(parts["data"]), g=geom, tc_res0=cat(parts["tc_res0"]), prc_node0=cat(parts["prc_node0"]),
        nnodes=base["node"] + 1, halfstep=cat(parts["halfstep"]), comp={k: cat(v) for k, v in comp.items()},
        max_layers=max(p.max_layers for p in preps), maxmb=max(p.maxmb for p in preps),
        samples=sum(p.samples for p in preps), image_ncomp=sum((p.image_ncomp for p in preps), []),
        image_box=sum((p.image_box for p in preps), []))


def gpu_bytes_needed(prep):
    """GPU memory one decode may use: the tile-component buffer and either its DWT copy or the output components
    (4 bytes per sample each; the copy is freed before the output is allocated); Tier-1 scratch of 28.7 KB per
    code-block slot (up to 30,720 slots); the compressed data and the gathered copy; the Tier-2 tables when Tier-2
    runs on the GPU; and 64 MB for CuPy's pools and the small tables."""
    own, ncb = _bytes_own(prep)
    return _bytes_shared(own, ncb)


T1_SLOT_BYTES = (4096 + 3080) * 4      # Tier-1 scratch of one code-block slot in the global-memory kernel
T1_MAX_SLOTS = 30720
POOL_ALLOWANCE = 64 << 20


def _bytes_own(prep):
    """(bytes a file needs of its own in a decode, its code-blocks): samples, data, Tier-2 tables."""
    ncb = len(prep.g.cb["tc"])
    data = int(prep.tile_len.sum())
    segcap = 3 * prep.maxmb + 2 if (np.asarray(prep.g.tc["cblk_style"]) & 0x05).any() else 2    # as run() sizes it
    own = 8 * prep.samples + data + 8 * ncb * segcap + 48 * ncb
    if not (NATIVE_T2 and _native.load() is not None):
        chunkcap = min(ncb * (prep.max_layers + (segcap if segcap > 2 else 1)), ncb + 3 * data) + 4096
        own += 20 * ncb * segcap + 20 * chunkcap + 16 * prep.nnodes + data
    return own, ncb


def _bytes_shared(own, ncb):
    """Add what one decode (one file or a merged group) needs once: Tier-1 slots (one launch for the whole group,
    at most T1_MAX_SLOTS) and an allowance for CuPy's pools and the small tables."""
    return own + min(ncb, T1_MAX_SLOTS) * T1_SLOT_BYTES + POOL_ALLOWANCE      # (covers the smaller "wpb" scratch)


def check_budget(prep):
    free = free_gpu_bytes()
    need = gpu_bytes_needed(prep)
    if need > BUDGET_FRACTION * free:            # first let go of the tables kept for other layouts, then decide
        drop_device_tables()
        free = free_gpu_bytes()
    if need > BUDGET_FRACTION * free:
        raise Unsupported(f"needs about {need >> 20} MB of GPU memory, more than {BUDGET_FRACTION:.0%} of the "
                          f"{free >> 20} MB free")


def comp_dtypes(prec, sgnd, dtype="narrow"):
    """The output type of each component: with dtype="narrow" the narrowest that holds every sample OpenJPEG can
    return for it (samples are clamped to the component's precision): uint8 / int8 up to 8 bits, uint16 / int16 up
    to 16, int32 above; with dtype="int32", int32 (OpenJPEG's own type)."""
    if dtype not in ("narrow", "int32"):
        raise ValueError(f"dtype must be 'narrow' or 'int32', not {dtype!r}")
    out = []
    for p, s in zip(prec, sgnd):
        p, s = int(p), bool(s)
        if dtype == "int32" or p > 16:
            out.append(np.dtype(np.int32))
        elif p > 8:
            out.append(np.dtype(np.int16 if s else np.uint16))
        else:
            out.append(np.dtype(np.int8 if s else np.uint8))
    return out


def decode_gpu(data: bytes, stream=None, t1_route=None, dtype="narrow") -> GpuImage:
    """One file on the GPU (a batch of one). t1_route: None (chosen from the decode's code-blocks and coding passes),
    or one of T1_ROUTES (the self-check runs all five Tier-1 kernels)."""
    mk = _Marks()
    mk.mark("start")
    prep = prepare(data)
    check_budget(prep)
    return run(prep, mk, t1_route, dtype)[0]


def decode_gpu_batch(datas, dtype="narrow", host=False):
    """Several files in one GPU pass: their code-blocks share the Tier-1 launch, their lines the DWT launches.
    Returns a list with a GpuImage, or the exception that declined it, per file. A file that sets an error bit
    is retried on its own, so that one bad file does not decline the others. With host=True each image's components
    are copied to host memory (to_host) as soon as it is decoded, so its GPU memory is free for the files after it;
    otherwise every result stays in GPU memory until the call returns and counts against the budget of the rest."""
    preps, results = [], [None] * len(datas)

    def keep(i, im):
        if host:
            im.components = to_host(im.components)
        results[i] = im
    for i, dat in enumerate(datas):
        try:
            preps.append((i, prepare(dat)))
        except (Unsupported, CodestreamError) as e:
            results[i] = e.with_traceback(None)      # (a kept traceback would keep its frames' arrays alive)
        except MemoryError:
            results[i] = Unsupported("out of host memory preparing the GPU decode")
    import cupy as cp

    def one(i, p):
        try:
            check_budget(p)
            keep(i, run(p, _Marks(), None, dtype)[0])
        except (GpuDeclined, Unsupported) as e2:
            results[i] = e2.with_traceback(None)     # (its frames may hold GPU buffers: let them go now)
        except Exception as e2:                    # noqa: BLE001
            if not (isinstance(e2, MemoryError) or is_gpu_error(e2)):
                raise
            results[i] = GpuFault(f"GPU error: {type(e2).__name__}: {e2}")
    # groups formed one after another from the memory free at that moment (earlier groups' outputs hold memory)
    pending = [(i, p, *_bytes_own(p)) for i, p in preps]
    # an image with many code-blocks fills the GPU on its own; merged into a batch it loses its layout's cached
    # tables, pays the merge's host work and crowds GPU memory. Whole Sentinel-2 products (bands of 29,671 to 473,344
    # code-blocks) took 1.7 to 3 times as long merged as band by band; with files of 16,000 blocks or more decoded on
    # their own the batch matched band by band (step 15, probe 19). Smaller files are merged as before.
    if BATCH_ALONE_CB:
        for x in [x for x in pending if x[3] >= BATCH_ALONE_CB]:
            one(x[0], x[1])
        pending = [x for x in pending if x[3] < BATCH_ALONE_CB]
    while pending:
        free = free_gpu_bytes()
        budget = BUDGET_FRACTION * free
        grp = [pending.pop(0)]
        own, ncb = grp[0][2], grp[0][3]
        while pending and _bytes_shared(own + pending[0][2], ncb + pending[0][3]) <= budget:
            own += pending[0][2]
            ncb += pending[0][3]
            grp.append(pending.pop(0))
        if os.environ.get("EJ2K_DEBUG_BATCH"):
            print(f"[batch] group of {len(grp)} files, estimate {_bytes_shared(own, ncb) >> 20} MB, budget "
                  f"{int(budget) >> 20} MB", flush=True)
        if len(grp) == 1:
            one(grp[0][0], grp[0][1])
            continue
        try:
            imgs = run(merge([g_[1] for g_ in grp]), _Marks(), None, dtype)
            for g_, im in zip(grp, imgs):
                keep(g_[0], im)
        except Exception as e:                      # noqa: BLE001
            if not isinstance(e, (GpuDeclined, Unsupported, MemoryError)) and not is_gpu_error(e):
                raise
            for g_ in grp:                         # find which file(s) set the error, or fit: one at a time
                one(g_[0], g_[1])
    return results


def run(prep, mk, t1_route=None, dtype="narrow"):
    """The GPU pipeline for one Prep (one image, or a merged batch): Tier-2 (native helper or GPU), gather, Tier-1,
    inverse DWT, MCT, DC shift and the copy into each image's components. Returns one GpuImage per image. If it
    raises, the device is synchronised first: no kernel of this decode (on any stream) is still writing into
    buffers that go back to CuPy's pool as the exception unwinds."""
    try:
        return _run(prep, mk, t1_route, dtype)
    except BaseException:
        try:
            import cupy as cp
            cp.cuda.Device().synchronize()
        except Exception:                       # noqa: BLE001  (a sticky CUDA error: nothing more to wait for)
            pass
        raise


_held = threading.local()                       # the device tables the running decode of this thread reads


def _run(prep, mk, t1_route=None, dtype="narrow"):
    """_run_body, holding a reference to every device table it reads (_dev) until it returns. Those tables also live
    in the layout cache, which drop_device_tables() may empty at any moment from another thread; a kernel still
    reading one must not see its memory reused. _run_body ends by reading the error word, which waits for every
    kernel of this decode (the head stream is joined into the current one); if it raises, run() waits for the whole
    device while this frame, and so the list, is still alive."""
    keep = []
    prev = getattr(_held, "tables", None)
    _held.tables = keep
    try:
        return _run_body(prep, mk, t1_route, dtype)
    finally:
        _held.tables = prev


def _run_body(prep, mk, t1_route=None, dtype="narrow"):
    import cupy as cp
    mod = _module()
    g = prep.g
    ntiles = len(prep.tile_off)
    ntc = len(g.tc["tile"])
    ncb = len(g.cb["tc"])
    styles = g.tc["cblk_style"]
    if (styles & 0x05).any():                 # TERMALL or BYPASS: many segments per code-block
        segcap = 3 * prep.maxmb + 2
    else:
        segcap = 2
    if ncb * segcap >= 1 << 31:                # the segment tables are indexed in int32 (cb_seg0)
        raise Unsupported(f"{ncb:,} code-blocks x {segcap} segments: segment tables beyond 2^31 entries")
    # every chunk (one segment piece of one code-block in one packet) costs at least 3 bits of its packet header,
    # so the tile data bounds their number; more than allocated sets E_CHUNKCAP and declines the file
    chunkcap = min(ncb * (prep.max_layers + (segcap if segcap > 2 else 1)),
                   ncb + 3 * int(prep.tile_len.sum())) + 4096
    res_nb = np.where(g.res["r"] == 0, 1, 3).astype(np.int32)
    nnodes = prep.nnodes
    host_tiledata = prep.host_tiledata
    npk = len(prep.pk)

    d = cp.asarray
    i32 = lambda a: d(np.ascontiguousarray(a, dtype=np.int32))      # noqa: E731
    i64 = lambda a: d(np.ascontiguousarray(a, dtype=np.int64))      # noqa: E731
    pkflat = np.ascontiguousarray(prep.pk.reshape(-1) if npk else np.zeros(4, np.int32), dtype=np.int32)
    tables = [np.ascontiguousarray(a, dtype=dt) for a, dt in (
        (prep.tile_off, np.int64), (prep.tile_len, np.int64), (host_tiledata, np.uint8), (prep.tile_pk0, np.int32),
        (prep.tile_npk, np.int32), (pkflat, np.int32), (prep.tile_tc0, np.int32), (prep.tile_sop, np.int32),
        (prep.tile_eph, np.int32), (prep.tc_res0, np.int32), (styles, np.int32), (g.res["band0"], np.int32),
        (res_nb, np.int32), (g.band["prc0"], np.int32), (g.band["empty"], np.int32), (g.band["numbps"], np.int32),
        (g.prc["cw"], np.int32), (g.prc["ch"], np.int32), (g.prc["cb0"], np.int32), (prep.prc_node0, np.int64))]
    use_native = NATIVE_T2 and _native.load() is not None
    xp = np if use_native else cp
    st = dict(
        tgt=[xp.zeros(nnodes, dtype=np.int32) for _ in range(4)],
        cb_numbps=xp.zeros(ncb, dtype=np.uint32), cb_numlenbits=xp.zeros(ncb, dtype=np.int32),
        cb_numsegs=xp.zeros(ncb, dtype=np.int32), cb_numnew=xp.zeros(ncb, dtype=np.int32),
        seg_len=xp.zeros(ncb * segcap, dtype=np.uint32), seg_passes=xp.zeros(ncb * segcap, dtype=np.int32),
        seg_max=xp.zeros(ncb * segcap, dtype=np.int32), seg_new=xp.zeros(ncb * segcap, dtype=np.int32),
        seg_newlen=xp.zeros(ncb * segcap, dtype=np.uint32), chunk_count=xp.zeros(1, dtype=np.uint64),
        chunk_off=xp.zeros(chunkcap, dtype=np.int64), chunk_len=xp.zeros(chunkcap, dtype=np.uint32),
        chunk_next=xp.full(chunkcap, -1, dtype=np.int64), cb_head=xp.full(ncb, -1, dtype=np.int64),
        cb_tail=xp.full(ncb, -1, dtype=np.int64), err=xp.zeros(1, dtype=np.uint32))
    order = (tables + st["tgt"] + [segcap] + [st[k] for k in (
        "cb_numbps", "cb_numlenbits", "cb_numsegs", "cb_numnew", "seg_len", "seg_passes", "seg_max", "seg_new",
        "seg_newlen")] + [chunkcap] + [st[k] for k in (
        "chunk_count", "chunk_off", "chunk_len", "chunk_next", "cb_head", "cb_tail", "err")])
    mk.mark("host")
    if use_native:
        ints = {i: (v if i != 34 else (v, 64)) for i, v in enumerate(order) if isinstance(v, int)}
        _native.t2_decode(ntiles, order, ints)
        e = int(st["err"][0])
        if e & ~NONFATAL:
            names = [ERR_NAMES[b] for b in range(32) if e & (1 << b) and b in ERR_NAMES and (1 << b) != NONFATAL]
            raise GpuDeclined("; ".join(names))
        # gather on the CPU, upload only the gathered code-block data
        # per code-block bytes (segments + FF FF each), where the gather puts them, and coding passes: one native loop
        cbb, h_dst, h_passes, total = _native.cb_sizes(ncb, segcap, st["cb_numsegs"], st["seg_len"], st["seg_passes"])
        h_cb_bytes = cbb
        h_gath = _pinned_bytes(total + 16)                           # every byte is written by the gather
        h_gath[-16:] = 0xFF
        _native.gather(ncb, st["cb_head"], st["chunk_next"], st["chunk_off"], st["chunk_len"], host_tiledata,
                       st["cb_numsegs"], segcap, st["seg_len"], h_dst, h_gath)
        mk.mark("t2")
        err = cp.asarray(st["err"])
        cb_numbps, cb_numsegs = d(st["cb_numbps"]), d(st["cb_numsegs"])
        seg_len, seg_passes = d(st["seg_len"]), d(st["seg_passes"])
        gathered, cb_dst = d(h_gath), d(h_dst)
    else:
        h_cb_bytes = None
        dev_tiledata = d(host_tiledata)
        args = [np.int32(ntiles)]
        for i, v in enumerate(order):
            if isinstance(v, int):
                args.append(np.int64(v) if i == 34 else np.int32(v))
            elif isinstance(v, np.ndarray):
                args.append(dev_tiledata if v is host_tiledata else d(v))
            else:
                args.append(v)
        tb = 32
        mod.get_function("t2_decode")(((ntiles + tb - 1) // tb,), (tb,), tuple(args))
        err = st["err"]
        cb_numbps, cb_numsegs, seg_len, seg_passes = st["cb_numbps"], st["cb_numsegs"], st["seg_len"], st["seg_passes"]
        chunk_off, chunk_len, chunk_next, cb_head = st["chunk_off"], st["chunk_len"], st["chunk_next"], st["cb_head"]
        mk.mark("t2")
        # gather (GPU Tier-2 path): per code-block size = sum of its segment lengths + 2 per segment
        segmat = seg_len.reshape(ncb, segcap).astype(cp.int64)
        live = cp.arange(segcap)[None, :] < cb_numsegs[:, None]
        cb_bytes = cp.where(live, segmat + 2, 0).sum(axis=1)
        cb_dst = cp.concatenate([cp.zeros(1, cp.int64), cp.cumsum(cb_bytes)[:-1]]) if ncb else cp.zeros(0, cp.int64)
        gcap = len(host_tiledata) + 2 * ncb * segcap + 16
        gathered = cp.full(gcap, 0xFF, dtype=cp.uint8)
        mod.get_function("gather_cblk")(((32 * ncb + 255) // 256,), (256,),
                                        (np.int32(ncb), cb_head, chunk_next, chunk_off, chunk_len, dev_tiledata,
                                         cb_numsegs, np.int32(segcap), seg_len, cb_dst, gathered))
    mk.mark("gather")

    # ---- Tier-1 into the tile component buffers
    out = cp.zeros(max(g.out_size, 1), dtype=cp.int32)
    cbtc = g.cb["tc"]
    # tables of the geometry only, kept with it (the layout cache reuses them for every file of that layout)
    cb_w = _geo(g, "cb_w", lambda: np.ascontiguousarray(g.cb["x1"] - g.cb["x0"], dtype=np.int32))
    cb_h = _geo(g, "cb_h", lambda: np.ascontiguousarray(g.cb["y1"] - g.cb["y0"], dtype=np.int32))
    cb_out = _geo(g, "cb_out", lambda: g.tc["offset"][cbtc] + g.cb["oy"] * g.tc["w"][cbtc] + g.cb["ox"])
    seg0 = _geo(g, ("seg0", segcap), lambda: (np.arange(ncb, dtype=np.int64) * segcap).astype(np.int32))
    xs = np if use_native else cp
    nsg = st["cb_numsegs"] if use_native else cb_numsegs
    sp = st["seg_passes"] if use_native else seg_passes
    if use_native:
        passes = h_passes
    else:
        live = xs.arange(segcap)[None, :] < nsg[:, None]
        passes = xs.where(live, sp.reshape(ncb, segcap), 0).sum(axis=1)
    nbps = st["cb_numbps"] if use_native else cb_numbps
    # lanes of a warp should decode alike blocks: sort by passes, bit-planes and size (longest first)
    cb_order = _native.t1_order(cb_w, cb_h, nbps, passes) if use_native and ncb else None   # counting sorts
    if cb_order is None:
        keys = (xs.asarray(cb_h), xs.asarray(cb_w), nbps.astype(np.int64), -passes.astype(np.int64))
        cb_order = xs.lexsort(xs.stack(keys)) if ncb else xs.zeros(0, np.int64)
    d_halfstep = _dev(g, "halfstep", lambda: _f32dev(prep.halfstep))
    if _INJECT is not None and "halfstep" in _INJECT:
        d_halfstep = _INJECT["halfstep"](d_halfstep)
    _tier1(mod, ncb, cb_order, use_native, i32, i64, cb_w, cb_h, g, cb_numbps, cb_numsegs, seg0, seg_len, seg_passes,
           cb_dst, gathered, styles, cbtc, cb_out, out, err, d_halfstep, nbps, passes, t1_route, h_cb_bytes)
    mk.mark("t1")
    if _INJECT is not None and "before_dwt" in _INJECT:
        _INJECT["before_dwt"](out, g)

    # ---- inverse DWT: for each level index, every tile component with that level, rows then columns; the 5/3 for
    # reversible tile components, the 9/7 (float) for irreversible ones
    out = _idwt(mod, g, prep.tc_res0, ntc, out, i32, i64, err)
    mk.mark("dwt")
    if _INJECT is not None and "before_finish" in _INJECT:
        _INJECT["before_finish"](out, g)

    # ---- MCT, DC shift, clamp, copy into each image's components (opj_j2k_update_image_data)
    C = prep.comp
    ncomp_all = len(C["x0"])
    fin = _dev(g, "finish_ranges", lambda: _finish_ranges(g, prep, ncomp_all, i32, i64))
    # every sample of a component is written by the finish when its tile components cover it (they always should);
    # otherwise the components start from zeros as before
    alloc = cp.empty if fin["covered"] else cp.zeros
    dts = comp_dtypes(C["prec"], C["sgnd"], dtype)
    comps = [alloc((int(C["h"][c]), int(C["w"][c])), dtype=dts[c]) for c in range(ncomp_all)]
    d_nb = _dev(g, ("C_nb", dtype), lambda: i32([dt.itemsize for dt in dts]))
    dst = cp.asarray(np.array([a.data.ptr for a in comps], dtype=np.uint64))
    dcv, vminv, vmaxv = (_dev(g, "C_" + k, lambda k=k: i32(C[k])) for k in ("dc", "vmin", "vmax"))
    cx0, cy0, cw_ = (_dev(g, "C_" + k, lambda k=k: i32(C[k])) for k in ("x0", "y0", "w"))
    is_float = (g.tc["transform"] == 0)
    d_tc_mct = _dev(g, "tc_mct", lambda: i32(prep.tile_mct[g.tc["tile"]].astype(np.int32)))
    d_float = _dev(g, "tc_float", lambda: i32(is_float.astype(np.int32)))
    d_off = _dev(g, "tc_off", lambda: i64(g.tc["offset"]))
    d_tw, d_tx0, d_ty0, d_tcomp, d_tcidx = (_dev(g, "tc_" + k, lambda k=k: i32(g.tc[k]))
                                            for k in ("w", "x0", "y0", "comp", "cidx"))
    for kname, kind in (("finish_all", "int"), ("finish_all97", "float")):
        total, nr, d_r0, d_rtc = fin[kind]
        if total:
            mod.get_function(kname)(
                ((total + 255) // 256,), (256,),
                (out, np.int64(total), np.int32(nr), d_r0, d_rtc, d_off, d_tw, d_tx0, d_ty0, d_tcomp, d_tc_mct,
                 d_float, d_tcidx, dcv, vminv, vmaxv, dst, cx0, cy0, cw_, d_nb) + ((err,) if kind == "float" else ()))
    mk.mark("finish")
    mk.done()
    e = int(err.get()[0])
    if e & ~NONFATAL:
        names = [ERR_NAMES[b] for b in range(32) if e & (1 << b) and b in ERR_NAMES and (1 << b) != NONFATAL]
        raise GpuDeclined("; ".join(names))
    imgs, c0 = [], 0
    for n, box in zip(prep.image_ncomp, prep.image_box):
        info = [dict(dx=int(C["dx"][c]), dy=int(C["dy"][c]), x0=int(C["x0"][c]), y0=int(C["y0"][c]),
                     w=int(C["w"][c]), h=int(C["h"][c]), prec=int(C["prec"][c]), sgnd=int(C["sgnd"][c]))
                for c in range(c0, c0 + n)]
        imgs.append(GpuImage(comps[c0:c0 + n], info, *box))
        c0 += n
    return imgs


def _tier1(mod, ncb, cb_order, use_native, i32, i64, cb_w, cb_h, g, cb_numbps, cb_numsegs, seg0, seg_len, seg_passes,
           cb_dst, gathered, styles, cbtc, cb_out, out, err, d_halfstep, nbps, passes, t1_route=None, cb_bytes=None):
    import cupy as cp
    if ncb == 0:
        return
    total_passes = int(passes.sum())
    if os.environ.get("EJ2K_DEBUG_T1"):
        print(f"[t1] code-blocks {ncb}, total passes {total_passes}", flush=True)
    area = _geo(g, "cb_area", lambda: cb_w.astype(np.int64) * cb_h.astype(np.int64))
    fw = _geo(g, "cb_fw", lambda: (cb_w.astype(np.int64) + 2) * ((cb_h.astype(np.int64) + 3) // 4 + 2))
    smem_fits = _geo(g, "smem_fits", lambda: 4 * (int(area.max()) + int(fw.max())) <= 48 * 1024)
    auto = t1_route is None
    lossless = _geo(g, "lossless", lambda: bool(np.asarray(g.tc["transform"])[cbtc].astype(bool).any()))  # any 5/3
    if auto:
        if not lossless:
            if total_passes <= T1_SMEM_PASSES and ncb <= T1_SMEM_LOSSY_MAX_CB:
                t1_route = "shared_opj"
            elif ncb <= T1_WPB_MAX_CB["lossy"]:
                t1_route = "wpb"
            else:
                t1_route = "wpb8"
        elif total_passes <= T1_SMEM_PASSES:
            t1_route = "shared_opj" if ncb <= T1_SMEM_OPJ_MAX_CB else "shared"
        elif total_passes <= T1_WPB_MAX_PASSES["lossless"] and ncb <= T1_WPB_MAX_CB["lossless"]:
            t1_route = "wpb"
        elif (total_passes <= T1_WPB_SPARSE_MAX_PASSES
              and int(_count_nonzero(passes)) <= T1_WPB_SPARSE_MAX_CB):     # code-blocks with any coding pass
            t1_route = "wpb"
        elif total_passes <= T1_WPB8_MAX_PASSES["lossless"] or ncb <= T1_WPB8_LOSSLESS_MAX_CB:
            t1_route = "wpb8"
        else:
            t1_route = "global"
    if os.environ.get("EJ2K_DEBUG_T1"):
        print(f"[t1] route {t1_route}", flush=True)
    if smem_fits and t1_route in ("shared", "shared_opj"):
        # little coding work: one thread per block, its coefficients and flags in shared memory (no L2 round
        # trips); 16-bit coefficients when every block's magnitudes stay below 2^14
        roi = np.asarray(g.tc["roishift"])[cbtc]
        nb = nbps.get() if hasattr(nbps, "get") else nbps
        narrow = bool(((nb.astype(np.int64) + roi) <= 13).all())
        data_words = (int(area.max()) + 1) // 2 if narrow else int(area.max())
        flag_words = int(fw.max())
        kname = ("t1_decode_smem16" if narrow else "t1_decode_smem") + ("_opj" if t1_route == "shared_opj" else "")
        _t1_launch(mod, kname, ncb, 1, ncb, cb_order, use_native, i32,
                   cb_w, cb_h, g, cb_numbps,
                   cb_numsegs, seg0, seg_len, seg_passes, cb_dst, gathered, styles, cbtc, i64, cb_out, out,
                   cp.empty(1, cp.int32), cp.empty(1, cp.uint32), err, d_halfstep, smem_words=data_words,
                   shared_mem=4 * (data_words + flag_words))
        return
    head = 0
    if (auto and not lossless and t1_route == "wpb" and smem_fits and cb_bytes is not None and use_native
            and int(np.max(cb_bytes)) * T1_WPB_SLOTS >= T1_SPLIT_TAIL * int(np.sum(cb_bytes))):
        head = T1_SPLIT_HEAD if T1_SPLIT_HEAD is not None else (8 if ncb <= T1_SPLIT_SMALL_CB else 4)
    joined = None
    if 0 < head < ncb:
        joined, cb_order = _t1_head(mod, head, ncb, cb_order, cb_bytes, use_native, i32, i64, cb_w, cb_h, g, cb_numbps,
                                    cb_numsegs, seg0, seg_len, seg_passes, cb_dst, gathered, styles, cbtc, cb_out, out,
                                    err, d_halfstep, nbps, area, fw)
        ncb -= head
    if os.environ.get("EJ2K_DEBUG_T1") and head:
        print(f"[t1] head of {head} code-blocks on the shared-memory kernel", flush=True)
    if t1_route in ("wpb", "wpb8"):                    # T1_CPW code-blocks per warp (one lane each decodes)
        cpw = T1_CPW[t1_route]
        t1b, grp = 64, 32 // cpw
        nblk = (min(ncb, T1_WPB_SLOTS * cpw) * grp + t1b - 1) // t1b      # (up to T1_WPB_SLOTS warps)
        nslots = nblk * t1b // grp                     # the kernel's slot count: scratch for every one
        scratch_d = cp.empty(nslots * 4096, dtype=cp.int32)
        scratch_f = cp.empty(nslots * 3080, dtype=cp.uint32)
        queue = cp.zeros(1, cp.int32)              # this launch's code-block queue (zeroed on this stream)
        _t1_launch(mod, "t1_decode_" + t1_route, nblk, t1b, ncb, cb_order, use_native, i32, cb_w, cb_h, g, cb_numbps,
                   cb_numsegs, seg0, seg_len, seg_passes, cb_dst, gathered, styles, cbtc, i64, cb_out, out, scratch_d,
                   scratch_f, err, d_halfstep, queue=queue)
        if joined is not None:
            cp.cuda.get_current_stream().wait_event(joined[0])     # the head's kernel too, before anything reads out
        del scratch_d, scratch_f, joined
        return
    nslots = min(ncb, 15 * 1024 * 2)
    nslots = max(32, -(-nslots // 32) * 32)              # whole warps: the scratch is interleaved by warp
    scratch_d = cp.empty(nslots * 4096, dtype=cp.int32)
    scratch_f = cp.empty(nslots * 3080, dtype=cp.uint32)
    t1b = 64
    nblk = (nslots + t1b - 1) // t1b
    _t1_launch(mod, "t1_decode", nblk, t1b, ncb, cb_order, use_native, i32, cb_w, cb_h, g, cb_numbps, cb_numsegs,
               seg0, seg_len, seg_passes, cb_dst, gathered, styles, cbtc, i64, cb_out, out, scratch_d, scratch_f, err,
               d_halfstep)
    del scratch_d, scratch_f


_HEAD_STREAMS = {}


def _t1_head(mod, head, ncb, cb_order, cb_bytes, use_native, i32, i64, cb_w, cb_h, g, cb_numbps, cb_numsegs, seg0,
             seg_len, seg_passes, cb_dst, gathered, styles, cbtc, cb_out, out, err, d_halfstep, nbps, area, fw):
    """Launches the shared-memory kernel (OpenJPEG-copies build) for the `head` code-blocks with the most compressed
    bytes on a second stream, after everything already queued on the current one (host arrays: the native Tier-2
    path). Returns (event, inputs) - the current stream waits on the event; the inputs stay referenced until then -
    and the order of the remaining code-blocks (unchanged otherwise)."""
    import cupy as cp
    hd = np.argsort(-np.asarray(cb_bytes), kind="stable")[:head]
    keep = np.ones(ncb, dtype=bool)
    keep[hd] = False
    co = np.asarray(cb_order)
    rest = co[keep[co]]
    hd_h = hd
    roi = np.asarray(g.tc["roishift"])[cbtc][hd_h]
    nb = np.asarray(nbps)[hd_h]
    narrow = bool(((nb.astype(np.int64) + roi) <= 13).all())
    data_words = (int(area[hd_h].max()) + 1) // 2 if narrow else int(area[hd_h].max())
    flag_words = int(fw[hd_h].max())
    kname = "t1_decode_smem16_opj" if narrow else "t1_decode_smem_opj"
    dev = cp.cuda.Device().id
    if dev not in _HEAD_STREAMS:
        _HEAD_STREAMS[dev] = cp.cuda.Stream(non_blocking=True)
    joined = _t1_launch(mod, kname, head, 1, head, hd, use_native, i32, cb_w, cb_h, g, cb_numbps, cb_numsegs, seg0,
                        seg_len, seg_passes, cb_dst, gathered, styles, cbtc, i64, cb_out, out, cp.empty(1, cp.int32),
                        cp.empty(1, cp.uint32), err, d_halfstep, smem_words=data_words,
                        shared_mem=4 * (data_words + flag_words), on_stream=_HEAD_STREAMS[dev])
    return joined, rest


def _idwt(mod, g, tc_res0, ntc, out, i32, i64, err):
    """Runs the plan; returns the buffer that holds the result (out, or the second buffer when no copy back)."""
    import cupy as cp
    plan, in_tmp = _dev(g, "dwt_plan", lambda: _dwt_plan(g, tc_res0, ntc, i32, i64))
    if not plan:
        return out
    tmp = cp.empty_like(out)
    for kname, grid, block, smem, args in plan:
        a = tuple({"OUT": out, "TMP": tmp, "ERR": err}[x] if isinstance(x, str) else x for x in args)
        if kname == "idwt53_rows":                 # (a long row: buffer views at the tile component's offset)
            base = args[0]
            a = (out[base:],) + args[1:-2] + (tmp[base:], err)
        mod.get_function(kname)(grid, block, a, shared_mem=smem)
    return tmp if in_tmp else out


def _dwt_plan(g, tc_res0, ntc, i32, i64):
    """Every launch of the inverse DWT for this geometry: per level index, every tile component with that level,
    rows then columns; the 5/3 for reversible tile components, the 9/7 for irreversible ones. Returns the launches
    and whether the result is left in the second buffer.

    Without a copy back (in_tmp): when every tile component has at least one level and every row fits the
    shared-memory row kernels, each level's columns (9/7 tiled, 5/3 one pass per column) leave their result in the
    second buffer; the next level's rows read that level's samples (its low-low quarter) from there, and the finish
    reads the last level's from there. Every sample still goes through the same operations; only where it is stored
    differs."""
    plan = []
    numres_tc = g.tc["numres"]
    is_float = g.tc["transform"] == 0
    maxres = int(numres_tc.max()) if ntc else 1
    rx0a, ry0a, rx1a, ry1a = (g.res[k] for k in ("x0", "y0", "x1", "y1"))
    in_tmp = bool(DWT97_COLS == "tiled" and ntc and (numres_tc >= 2).all()
                  and int((rx1a - rx0a).max()) <= 12288)
    d_off = i64(g.tc["offset"])
    d_stride = i32(g.tc["w"])
    for r in range(1, maxres):
        sel0 = np.nonzero(numres_tc > r)[0]
        if len(sel0) == 0:
            continue
        cur0 = tc_res0[sel0] + r
        prv0 = cur0 - 1
        rw0 = (rx1a[cur0] - rx0a[cur0]).astype(np.int64)
        rh0 = (ry1a[cur0] - ry0a[cur0]).astype(np.int64)
        live0 = (rw0 > 0) & (rh0 > 0)
        a_rw, a_rh, a_hsn, a_vsn = (np.zeros(ntc, np.int64) for _ in range(4))
        a_hc, a_vc = np.zeros(ntc, np.int64), np.zeros(ntc, np.int64)
        a_rw[sel0], a_rh[sel0] = rw0, rh0
        a_hsn[sel0] = rx1a[prv0] - rx0a[prv0]
        a_vsn[sel0] = ry1a[prv0] - ry0a[prv0]
        a_hc[sel0], a_vc[sel0] = rx0a[cur0] % 2, ry0a[cur0] % 2
        d_rw, d_rh, d_hsn, d_vsn, d_hc, d_vc = (i32(a) for a in (a_rw, a_rh, a_hsn, a_vsn, a_hc, a_vc))
        for flt in (False, True):
            m = live0 & (is_float[sel0] == flt)
            sel, rw, rh = sel0[m], rw0[m], rh0[m]
            if len(sel) == 0:
                continue
            small = rw <= 12288
            if small.any():
                ssel, srh = sel[small], rh[small]
                job_tc = np.repeat(ssel, srh)
                job_y = np.arange(int(srh.sum())) - np.repeat(np.concatenate([[0], np.cumsum(srh)[:-1]]), srh)
                mrw = int(rw[small].max())
                nthr = min(256, max(32, ((mrw // 2 + 31) // 32) * 32))
                if in_tmp and r >= 2:              # the previous level's result is in the second buffer
                    plan.append(("idwt97_rows_ll" if flt else "idwt53_rows_ll", (len(job_tc),), (nthr,), 4 * mrw,
                                 ("OUT", "TMP", i32(job_tc), i32(job_y), d_off, d_stride, d_rw, d_hsn, d_hc, d_vsn)
                                 + (() if flt else ("ERR",))))
                else:
                    plan.append(("idwt97_rows_batch" if flt else "idwt53_rows_batch", (len(job_tc),), (nthr,),
                                 4 * mrw, ("OUT", i32(job_tc), i32(job_y), d_off, d_stride, d_rw, d_hsn, d_hc)
                                 + (() if flt else ("ERR",))))
            big = np.nonzero(~small)[0]
            if len(big):                              # rows too long for shared memory: one thread per row
                assert not in_tmp
                if flt:
                    bsel, brh = sel[big], rh[big]
                    job_tc = np.repeat(bsel, brh)
                    job_y = np.arange(int(brh.sum())) - np.repeat(np.concatenate([[0], np.cumsum(brh)[:-1]]), brh)
                    nj = len(job_tc)
                    plan.append(("idwt97_lines_batch", ((nj + 127) // 128,), (128,), 0,
                                 ("OUT", "TMP", np.int32(nj), np.int32(0), i32(job_tc), i32(job_y), d_off, d_stride,
                                  d_rw, d_hsn, d_hc)))
                else:
                    for t_i in big:
                        tci = int(sel[t_i])
                        plan.append(("idwt53_rows", ((int(rh[t_i]) + 127) // 128,), (128,), 0,
                                     (int(g.tc["offset"][tci]), np.int64(int(g.tc["w"][tci])), np.int32(int(rw[t_i])),
                                      np.int32(int(rh[t_i])), np.int32(int(a_hsn[tci])), np.int32(int(a_hc[tci])),
                                      "TMP", "ERR")))
            if flt and DWT97_COLS != "lines":        # columns in shared-memory tiles of 32 x 64, into the second buffer
                ncx, ncy = (rw + 31) // 32, (rh + 63) // 64
                nt = ncx * ncy
                job_tc = np.repeat(sel, nt)
                t_in = np.arange(int(nt.sum())) - np.repeat(np.concatenate([[0], np.cumsum(nt)[:-1]]), nt)
                rep_ncx = np.repeat(ncx, nt)
                job_x, job_y = 32 * (t_in % rep_ncx), 64 * (t_in // rep_ncx)
                nj = len(job_tc)
                jt, jx, jy = i32(job_tc), i32(job_x), i32(job_y)
                plan.append(("idwt97_cols_tiled", (nj,), (32, 8), 0,
                             ("OUT", "TMP", np.int32(nj), jt, jx, jy, d_off, d_stride, d_rw, d_rh, d_vsn, d_vc)))
                if not in_tmp:                        # copied back once every tile has read its source rows
                    plan.append(("idwt97_cols_back", (nj,), (32, 8), 0,
                                 ("OUT", "TMP", np.int32(nj), jt, jx, jy, d_off, d_stride, d_rw, d_rh)))
                continue
            job_tc = np.repeat(sel, rw)
            job_x = np.arange(int(rw.sum())) - np.repeat(np.concatenate([[0], np.cumsum(rw)[:-1]]), rw)
            nj = len(job_tc)
            if flt:
                plan.append(("idwt97_lines_batch", ((nj + 127) // 128,), (128,), 0,
                             ("OUT", "TMP", np.int32(nj), np.int32(1), i32(job_tc), i32(job_x), d_off, d_stride, d_rh,
                              d_vsn, d_vc)))
            elif in_tmp:                              # one pass per column, the result left in the second buffer
                plan.append(("idwt53_cols_tmp", ((nj + 127) // 128,), (128,), 0,
                             ("OUT", "TMP", np.int32(nj), i32(job_tc), i32(job_x), d_off, d_stride, d_rh, d_vsn,
                              d_vc, "ERR")))
            else:
                plan.append(("idwt53_cols_batch", ((nj + 127) // 128,), (128,), 0,
                             ("OUT", "TMP", np.int32(nj), i32(job_tc), i32(job_x), d_off, d_stride, d_rw, d_rh, d_vsn,
                              d_vc, "ERR")))
    return plan, in_tmp


def _finish_ranges(g, prep, ncomp_all, i32, i64):
    """The compact index ranges of the two finish kernels: each tile component with finish work, reversible ones
    for finish_all and irreversible ones for finish_all97. Components 1 and 2 of an MCT tile have none (the
    component-0 thread writes all three, as before). Also whether the tile components cover every component."""
    ntc = len(g.tc["tile"])
    off = g.tc["offset"].astype(np.int64)
    size = np.diff(np.append(off, np.int64(g.out_size))) if ntc else np.zeros(0, np.int64)
    mct = prep.tile_mct[g.tc["tile"]].astype(bool) if ntc else np.zeros(0, bool)
    cidx = g.tc["cidx"]
    work = ~(mct & ((cidx == 1) | (cidx == 2))) & (size > 0)
    flt = g.tc["transform"] == 0
    res = {}
    for kind, m in (("int", work & ~flt), ("float", work & flt)):
        tcs = np.nonzero(m)[0]
        sz = size[tcs]
        r0 = np.concatenate([[0], np.cumsum(sz)[:-1]]).astype(np.int64) if len(tcs) else np.zeros(1, np.int64)
        res[kind] = (int(sz.sum()), len(tcs), i64(r0), i32(tcs if len(tcs) else np.zeros(1, np.int32)))
    C = prep.comp
    per = np.bincount(g.tc["comp"], weights=size, minlength=ncomp_all) if ntc else np.zeros(ncomp_all)
    res["covered"] = bool(np.array_equal(per.astype(np.int64),
                                         C["w"].astype(np.int64) * C["h"].astype(np.int64)))
    return res


def ceil(a, b):
    return -(-a // b)


def _count_nonzero(a):
    """Non-zero entries of a NumPy or CuPy array, as a Python int."""
    return int(a.count_nonzero() if hasattr(a, "count_nonzero") else (a != 0).sum())


def _geo(g, key, make):
    """A host table (or value) derived from the geometry only, kept on the geometry object like _dev's."""
    cache = g.__dict__.setdefault("_hostcache", {})
    v = cache.get(key)
    if v is None:
        v = make()
        cache[key] = v
    return v


def _dev(g, key, make):
    """A device table derived from the geometry only, kept on the geometry object: the layout cache keeps one
    geometry per layout, so a later file with the same layout reuses its tables without any upload."""
    cache = g.__dict__.setdefault("_devcache", {})
    v = cache.get(key)
    if v is None:
        import cupy as cp
        v = make()
        cp.cuda.get_current_stream().synchronize()   # (another thread's stream may read it next)
        cache[key] = v
    keep = getattr(_held, "tables", None)
    if keep is not None:
        keep.append(v)                              # held by the running decode (_run) until it returns
    return v


def _f32dev(a):
    import cupy as cp
    return cp.asarray(np.ascontiguousarray(a, dtype=np.float32))


def halfstep_cb(g, cs):
    """Per code-block 0.5f * band->stepsize, computed as OpenJPEG does (tcd.c opj_tcd_init_tile, decoder, 9/7):
    stepsize = (float)((1.0 + mant / 2048.0) * pow(2.0, Rb - expn)) with Rb = prec (log2_gain is 0 for the 9/7
    decoder, BUG_WEIRD_TWO_INVK), then 0.5f * stepsize in float (t1.c)."""
    comp = g.tc["comp"][g.band["tc"]]
    prec = np.array(cs.prec, dtype=np.int64)[comp]
    step = ((1.0 + g.band["mant"].astype(np.float64) / 2048.0) *
            np.ldexp(1.0, (prec - g.band["expn"]).astype(np.int64))).astype(np.float32)
    half = np.float32(0.5) * step
    return half[g.cb["band"]]


def _t1_launch(mod, kname, nblk, t1b, nk, order_k, use_native, i32, cb_w, cb_h, g, cb_numbps, cb_numsegs, seg0,
               seg_len, seg_passes, cb_dst, gathered, styles, cbtc, i64, cb_out, out, scratch, scratch_f, err,
               halfstep, smem_words=0, shared_mem=0, on_stream=None, queue=None):
    """One Tier-1 launch on the current stream; with on_stream, on that stream after everything queued on the
    current one (inputs are uploaded on the current stream), returning (event recorded after it, its arguments)."""
    import cupy as cp
    order_dev = i32(order_k) if use_native else order_k.astype(cp.int32)
    args = (np.int32(nk), order_dev, _dev(g, "cb_w", lambda: i32(cb_w)), _dev(g, "cb_h", lambda: i32(cb_h)),
         _dev(g, "cb_band", lambda: i32(g.cb["bandno"])), cb_numbps, cb_numsegs,
         _dev(g, ("seg0", len(seg0)), lambda: i32(seg0)), seg_len, seg_passes, cb_dst, gathered,
         _dev(g, "cb_style", lambda: i32(styles[cbtc])), _dev(g, "cb_roi", lambda: i32(g.tc["roishift"][cbtc])),
         _dev(g, "cb_rev", lambda: i32(g.tc["transform"][cbtc])), halfstep, _dev(g, "cb_out", lambda: i64(cb_out)),
         _dev(g, "cb_stride", lambda: i32(g.tc["w"][cbtc])), out, scratch,
         scratch_f, err, np.int32(smem_words), queue if queue is not None else cp.zeros(1, cp.int32))
    fn = mod.get_function(kname)
    if on_stream is None:
        fn((nblk,), (t1b,), args, shared_mem=shared_mem)
        return None
    ready = cp.cuda.Event(disable_timing=True)
    ready.record(cp.cuda.get_current_stream())
    on_stream.wait_event(ready)
    with on_stream:
        fn((nblk,), (t1b,), args, shared_mem=shared_mem)
    done = cp.cuda.Event(disable_timing=True)
    done.record(on_stream)
    return done, args
