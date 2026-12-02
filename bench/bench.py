"""Speed and exactness of JPEG 2000 decoders, one image at a time, from bytes in host memory.

python bench/bench.py --out <json> [--sets sizes,ladder-L-rgb8,ladder-L-gray16,medical,satellite] [--gpu-runs 7]

Decoders: exact-gpu-jpeg2000 on its GPU route (result in GPU memory, synchronised) and through decode(), which
sends a small image to OpenJPEG on all CPU threads (cpu_below, measured per machine), nvJPEG2000 (GPU memory), OpenJPEG 2.5.4 on 1 and on
8 threads (result in host memory), Pillow (OpenJPEG inside Pillow; result in host memory). End to end, the two GPU
decoders again with the result copied to host memory: decode(to_host=True) (narrow output types) and nvJPEG2000's
output copied by the same code (_decoder.to_host: page-locked arrays from a pool, reused from the warm-up decode on;
before step 12 both used .get() into fresh pageable memory, 2.4 against 6.0 GB/s here). Each decoder: one
warm-up decode, then the median of several (--gpu-runs and --cpu-runs, 7 each; a CPU decode that takes over 2 s
is timed once). File reads
are not timed. Every result is compared with OpenJPEG's samples: identical, or the largest difference.
Memory: before each GPU decoder runs on a file, CuPy's cached blocks are released, and nvJPEG2000 gets a fresh
handle per file that is destroyed afterwards, so neither decoder's memory pushes the other into Windows' paging of
GPU memory (which, on a 121 MP file, made a decode eight times slower).
Clocks: before each GPU decoder's warm-up decode the GPU runs a plain kernel for at least 75 ms (--gpu-warm-ms; 0
turns it off) and then on until NVML reports performance state P0-P2 and an SM clock of at least 95% of the device's
maximum (GTX 1070: 1,911 MHz; it holds 1,873-1,885 under load), for at most 1 s, the same for both GPU decoders, so
neither is timed on a clock that dropped while the CPU decoders of the previous file ran. Our decoder runs first
after the CPU decoders, so a drop hit it and not nvJPEG2000. The SM clock and performance state (NVML, read through
the driver's own library) before and after that warm-up and after the timed runs are stored with each GPU decoder's
result (sm_mhz, pstate). Why both checks: measured without the warm-up, a decode after the CPU decoders
could start at 670 MHz instead of 1,873 and take 2.3x as long, for both GPU decoders alike; a fixed 75 ms still
left the clock at 139-708 MHz (P5 or P8) before some decodes, up to 1.27x slower; and a threshold of 3/4 of the
maximum was not enough either, because the clock rises in steps (139, 1,506, 1,657, 1,835 MHz) and decodes that
started at 1,506 were up to 1.22x slower (earlier release runs, not kept in the repository).
sm_mhz, pstate and warm_ms (the warm-up's length) are stored with each GPU decoder's result.
"""
import argparse
import io
import json
import os
import platform
import statistics
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
sys.path.insert(0, HERE)
import numpy as np                                                    # noqa: E402
import cupy as cp                                                     # noqa: E402
import corpus                                                         # noqa: E402
os.environ.setdefault("EJ2K_NO_MEASURE", "1")
import exact_gpu_jpeg2000 as ej2k                                     # noqa: E402
from exact_gpu_jpeg2000 import _decoder, _openjpeg, _codestream as csp   # noqa: E402

SET_DIRS = {
    "sizes": "generated/sizes/L-rgb8",
    "sizes-lossy": "generated/sizes/Y-rgb8",
    "ladder-L-rgb8": "generated/ladder/ladder-L-rgb8",
    "ladder-L-gray16": "generated/ladder/ladder-L-gray16",
    "ladder-Y-rgb8": "generated/ladder/ladder-Y-rgb8",
    "medical": "nema-j2k",
    "medical-lossy": "nema-j2k",
    "satellite": "sentinel2",
    "bpp-lossy": "generated/bpp/Y-rgb8",
    "bpp-lossless": "generated/bpp/L-rgb8",
}


LAST_RUNS = []                         # every timed run of the last timed() call, in ms
LAST_CLOCK = {}                        # the SM clock / performance state around the last GPU warm-up
GPU_WARM_MS = 75.0
GPU_WARM_MAX_MS = 1000.0


class _Nvml:
    """The SM clock and performance state of GPU 0 through the driver's NVML library (ctypes; None if absent)."""

    def __init__(self):
        import ctypes
        self.lib, self.h = None, None
        for name in ("nvml.dll", "libnvidia-ml.so.1"):
            try:
                lib = ctypes.CDLL(name)
                if lib.nvmlInit_v2() == 0:
                    h = ctypes.c_void_p()
                    if lib.nvmlDeviceGetHandleByIndex_v2(0, ctypes.byref(h)) == 0:
                        self.lib, self.h = lib, h
                break
            except OSError:
                continue

    def read(self):
        import ctypes
        if self.lib is None:
            return None, None
        mhz, ps = ctypes.c_uint(), ctypes.c_int()
        a = self.lib.nvmlDeviceGetClockInfo(self.h, 1, ctypes.byref(mhz))        # NVML_CLOCK_SM
        b = self.lib.nvmlDeviceGetPerformanceState(self.h, ctypes.byref(ps))
        return (mhz.value if a == 0 else None), (ps.value if b == 0 else None)

    def max_sm(self):
        import ctypes
        if self.lib is None:
            return None
        mhz = ctypes.c_uint()
        return mhz.value if self.lib.nvmlDeviceGetMaxClockInfo(self.h, 1, ctypes.byref(mhz)) == 0 else None


_NVML = None


def gpu_warm():
    """A plain kernel (not timed) for at least GPU_WARM_MS, then on until NVML reports P0-P2 and an SM clock of at
    least 95% of the maximum (at most GPU_WARM_MAX_MS; without NVML just GPU_WARM_MS); the SM clock before and
    after it and its length in LAST_CLOCK."""
    global _NVML
    if _NVML is None:
        _NVML = _Nvml()
    c0, p0 = _NVML.read()
    ms = 0.0
    if GPU_WARM_MS > 0:
        top = _NVML.max_sm()
        x = cp.ones(1 << 22, dtype=cp.float32)
        t0 = time.perf_counter()
        while True:
            for _ in range(8):
                x *= 1.0000001
            cp.cuda.Device().synchronize()
            ms = 1e3 * (time.perf_counter() - t0)
            if ms < GPU_WARM_MS:
                continue
            c, p = _NVML.read()
            if c is None or top is None or ms >= GPU_WARM_MAX_MS or (p is not None and p <= 2 and 20 * c >= 19 * top):
                break
        del x
    c1, p1 = _NVML.read()
    LAST_CLOCK.clear()
    LAST_CLOCK.update(sm_mhz=[c0, c1], pstate=[p0, p1], warm_ms=round(ms, 1))


def timed(fn, runs, sync=False):
    if sync:
        gpu_warm()
    else:
        LAST_CLOCK.clear()
    r = fn()
    if sync:
        cp.cuda.Device().synchronize()
    ts = []
    for _ in range(runs):
        r = None                       # the previous result is released first: one result in memory at a time
        t0 = time.perf_counter()
        r = fn()
        if sync:
            cp.cuda.Device().synchronize()
        ts.append(time.perf_counter() - t0)
        if not sync and ts[-1] > 2.0:
            break
    LAST_RUNS[:] = [round(1e3 * x, 2) for x in ts]
    if sync and _NVML is not None:                 # the clock again after the timed runs (a drop during them shows)
        c2, p2 = _NVML.read()
        LAST_CLOCK["sm_mhz"] = LAST_CLOCK.get("sm_mhz", [None, None]) + [c2]
        LAST_CLOCK["pstate"] = LAST_CLOCK.get("pstate", [None, None]) + [p2]
    return r, statistics.median(ts), len(ts)


def compare(ref_comps, comps):
    if len(ref_comps) != len(comps):
        return {"identical": False, "why": "component count"}
    mx = 0
    for a, b in zip(ref_comps, comps):
        b = b.get() if hasattr(b, "get") else np.asarray(b)
        if a.shape != b.shape:
            return {"identical": False, "why": f"shape {b.shape} vs {a.shape}"}
        d = int(np.abs(a.astype(np.int64) - b.astype(np.int64)).max())
        mx = max(mx, d)
    return {"identical": mx == 0, "max_diff": mx}


def pillow_comps(data):
    from PIL import Image
    im = Image.open(io.BytesIO(data))
    im.load()
    a = np.asarray(im)
    return [a] if a.ndim == 2 else [a[..., i] for i in range(a.shape[2])], im.mode


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--sets", default="sizes,ladder-L-rgb8,ladder-L-gray16,medical,satellite")
    ap.add_argument("--gpu-runs", type=int, default=7)
    ap.add_argument("--cpu-runs", type=int, default=7)
    ap.add_argument("--no-pillow", action="store_true")
    ap.add_argument("--gpu-warm-ms", type=float, default=75.0)
    a = ap.parse_args()
    global GPU_WARM_MS
    GPU_WARM_MS = a.gpu_warm_ms
    try:
        import nvjpeg2k
        nvj = nvjpeg2k.NvJpeg2k()
        nvj_version = nvj.version()
    except Exception as e:                       # noqa: BLE001
        nvj, nvj_version = None, f"unavailable: {e}"
    import PIL
    from PIL import features
    props = cp.cuda.runtime.getDeviceProperties(0)
    out = {"machine": {"gpu": props["name"].decode(), "cpu": platform.processor(), "python": sys.version.split()[0],
                       "cupy": cp.__version__, "openjpeg": _openjpeg.version(), "openjpeg_path": _openjpeg.library_path(),
                       "pillow": PIL.__version__, "pillow_openjpeg": features.version_codec("jpg_2000"),
                       "nvjpeg2k": nvj_version, "date": time.strftime("%Y-%m-%d %H:%M"),
                       "routes": ej2k.device_report()["routes"]},
           "files": []}
    for set_name in a.sets.split(","):
        d = os.path.join(corpus.ROOT, SET_DIRS[set_name])
        names = sorted(os.listdir(d))
        if set_name.startswith("sizes"):  # noqa: SIM102
            names.sort(key=lambda n: float(n.replace("MP.j2k", "")))
        for n in names:
            p = os.path.join(d, n)
            if not corpus.is_j2k(p):
                continue
            data = open(p, "rb").read()
            if set_name == "medical" and "J2KI" in n:
                continue
            if set_name == "medical-lossy" and "J2KI" not in n:
                continue
            ref = _openjpeg.decode(data)
            px = (ref.x1 - ref.x0) * (ref.y1 - ref.y0)
            rec = {"set": set_name, "file": n, "bytes": len(data), "mp": px / 1e6, "bpp": 8 * len(data) / px,
                   "ncomp": len(ref.comps), "prec": ref.info[0]["prec"], "decoders": {}}
            pool = cp.get_default_memory_pool()
            pool.free_all_blocks()
            # exact-gpu-jpeg2000
            try:
                img, t, k = timed(lambda: _decoder.decode_gpu(data), a.gpu_runs, sync=True)
                rec["decoders"]["exact-gpu-jpeg2000"] = dict(ms=1e3 * t, runs=k, runs_ms=list(LAST_RUNS),
                                                             **LAST_CLOCK, **compare(ref.comps, img.components))
            except (csp.Unsupported, csp.CodestreamError, _decoder.GpuDeclined) as e:
                rec["decoders"]["exact-gpu-jpeg2000"] = {"declined": str(e)}
            img = None
            pool.free_all_blocks()
            img, t, k = timed(lambda: ej2k.decode(data), a.gpu_runs, sync=True)
            rec["decoders"]["exact-gpu-jpeg2000, decode()"] = dict(ms=1e3 * t, runs=k, route=img.path,
                                                                   runs_ms=list(LAST_RUNS), **LAST_CLOCK,
                                                                   **compare(ref.comps, img.components))
            # end to end: the result in host memory (decode(to_host=True): the download included; the CPU route
            # skips its upload)
            img = None
            pool.free_all_blocks()
            img, t, k = timed(lambda: ej2k.decode(data, to_host=True), a.gpu_runs, sync=True)
            rec["decoders"]["exact-gpu-jpeg2000, decode(), to host"] = dict(
                ms=1e3 * t, runs=k, route=img.path, dtypes=[str(c.dtype) for c in img.components],
                **compare(ref.comps, img.components))
            # nvJPEG2000 (a fresh handle per file, destroyed after it)
            if nvj is not None:
                img = None
                pool.free_all_blocks()
                nv = None
                try:
                    nv = nvjpeg2k.NvJpeg2k()
                    comps, t, k = timed(lambda: nv.decode(data), a.gpu_runs, sync=True)
                    rec["decoders"]["nvJPEG2000"] = dict(ms=1e3 * t, runs=k, runs_ms=list(LAST_RUNS), **LAST_CLOCK,
                                                         **compare(ref.comps, comps))
                    del comps
                    # end to end: its output (uint8 / uint16 / int16) copied to host memory by the same code as ours
                    comps, t, k = timed(lambda: _decoder.to_host(nv.decode(data)), a.gpu_runs, sync=True)
                    rec["decoders"]["nvJPEG2000, to host"] = dict(ms=1e3 * t, runs=k,
                                                                  dtypes=[str(c.dtype) for c in comps])
                    del comps
                except Exception as e:           # noqa: BLE001
                    rec["decoders"]["nvJPEG2000"] = {"error": str(e)[:200]}
                finally:
                    if nv is not None:
                        nv.close()
                pool.free_all_blocks()
            # OpenJPEG 1 and 8 threads
            for th in (1, 8):
                r, t, k = timed(lambda: _openjpeg.decode(data, threads=th), a.cpu_runs)
                rec["decoders"][f"OpenJPEG, {th} thread{'s' if th > 1 else ''}"] = dict(ms=1e3 * t, runs=k,
                                                                                       runs_ms=list(LAST_RUNS),
                                                                                       **compare(ref.comps, r.comps))
            if not a.no_pillow:
                try:
                    (pc, mode), t, k = timed(lambda: pillow_comps(data), a.cpu_runs)
                    rec["decoders"]["Pillow"] = dict(ms=1e3 * t, runs=k, runs_ms=list(LAST_RUNS), mode=mode,
                                                     **compare(ref.comps, pc))
                except Exception as e:           # noqa: BLE001
                    rec["decoders"]["Pillow"] = {"error": str(e)[:200]}
            out["files"].append(rec)
            line = " ".join(f"{k.split(',')[0][:12]}={v.get('ms', float('nan')):.1f}{'' if v.get('identical', True) else '*'}"
                            for k, v in rec["decoders"].items())
            print(f"{set_name:16s} {n:28s} {rec['mp']:7.2f} MP {rec['bpp']:5.2f} bpp  {line}", flush=True)
            json.dump(out, open(a.out, "w"), indent=1)
    json.dump(out, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
