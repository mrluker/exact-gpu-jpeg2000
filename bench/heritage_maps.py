"""Large single images one at a time (the Library of Congress map masters): for each file, the route decode() takes
and why, its time, this library's GPU route (decode_gpu) when the image fits the GPU budget, OpenJPEG on all CPU
threads, and whether the GPU result equals OpenJPEG's samples. One file in memory at a time; OpenJPEG's reference is
skipped for images above --max-ref-mp (its int32 output needs 4 bytes per sample in host memory).

python bench/heritage_maps.py --out <json> <files...> [--runs 3] [--max-ref-mp 400] [--nvj]
--nvj times nvJPEG2000 instead (its own process), median of --runs, with NVML sampling.
"""
import argparse
import gc
import json
import os
import statistics
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.environ.get("EJ2K_PKG") or os.path.join(HERE, "..", "src"))
sys.path.insert(0, HERE)
os.environ.setdefault("EJ2K_NO_MEASURE", "1")
import numpy as np                                                    # noqa: E402
import cupy as cp                                                     # noqa: E402
from nvj_series import Nvml, Sampler, warm                            # noqa: E402


def med(fn, k):
    ts = []
    for _ in range(k):
        cp.cuda.Device().synchronize()
        t = time.perf_counter()
        r = fn()
        cp.cuda.Device().synchronize()
        ts.append(1e3 * (time.perf_counter() - t))
        del r
        gc.collect()
    return statistics.median(ts), ts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--max-ref-mp", type=float, default=400.0)
    ap.add_argument("--nvj", action="store_true")
    ap.add_argument("files", nargs="+")
    a = ap.parse_args()
    nvml = Nvml()
    res = []
    for p in a.files:
        data = open(p, "rb").read()
        r = dict(file=os.path.basename(p), bytes=len(data))
        if a.nvj:
            import nvjpeg2k
            h = nvjpeg2k.NvJpeg2k()
            try:
                c = h.decode(data)
                r["shape"] = list(c[0].shape)
                del c
                warm()
                with Sampler(nvml) as s:
                    r["nvj_ms"], r["nvj_runs_ms"] = med(lambda: h.decode(data), a.runs)
                r["nvml"] = s.summary()
            except Exception as e:                    # noqa: BLE001
                r["nvj_error"] = f"{type(e).__name__}: {e}"[:200]
            finally:
                h.close()
                cp.get_default_memory_pool().free_all_blocks()
        else:
            import exact_gpu_jpeg2000 as ej2k
            from exact_gpu_jpeg2000 import _decoder, _openjpeg
            try:
                img = ej2k.decode(data)
            except MemoryError as e:
                r["decode_error"] = f"MemoryError: {e}"[:200]
                res.append(r)
                print(json.dumps(r), flush=True)
                json.dump(res, open(a.out, "w"), indent=1)
                gc.collect()
                continue
            r.update(route=img.path, reason=img.reason, shape=list(img.components[0].shape),
                     ncomp=len(img.components))
            mp = img.components[0].shape[0] * img.components[0].shape[1] / 1e6
            r["mp"] = round(mp, 2)
            del img
            gc.collect()
            cp.get_default_memory_pool().free_all_blocks()
            warm()
            r["decode_ms"], _ = med(lambda: ej2k.decode(data), a.runs)
            cp.get_default_memory_pool().free_all_blocks()
            try:
                g = _decoder.decode_gpu(data)
                if mp <= a.max_ref_mp:
                    ref = _openjpeg.decode(data, threads=os.cpu_count())
                    r["identical"] = all(np.array_equal(x.get(), y) for x, y in zip(g.components, ref.comps))
                    del ref
                else:
                    r["identical"] = None                   # not checked: reference too large for host memory
                del g
                gc.collect()
                cp.get_default_memory_pool().free_all_blocks()
                warm()
                with Sampler(nvml) as s:
                    r["gpu_ms"], r["gpu_runs_ms"] = med(lambda: _decoder.decode_gpu(data), a.runs)
                r["gpu_nvml"] = s.summary()
            except (_decoder.GpuDeclined, _decoder.Unsupported, _decoder.CodestreamError) as e:
                r["gpu_declined"] = f"{type(e).__name__}: {e}"[:200]
            cp.get_default_memory_pool().free_all_blocks()
            if mp <= a.max_ref_mp:
                r["openjpeg_all_threads_ms"], _ = med(lambda: _openjpeg.decode(data, threads=os.cpu_count()),
                                                      max(1, a.runs // 2))
        res.append(r)
        print(json.dumps(r), flush=True)
        json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
