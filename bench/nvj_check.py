"""One large image at a time, checked: nvJPEG2000's decode time (median of 5 after one warm-up decode) with where it goes
(parse / decode call / wait for the GPU), process CPU time against wall time, and NVML samples every 10 ms during the
timed decodes (SM clock, GPU memory in use, utilisation), plus GPU memory before and after. --ours times this library's
decode_gpu the same way, in another process. For results that look out of line (a 120 MP Sentinel-2 band taking
nvJPEG2000 four seconds), to tell a real cost from paging or a low clock.

python bench/nvj_check.py --out <json> <file> [<file> ...] [--ours]"""
import argparse
import json
import os
import statistics
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.environ.get("EJ2K_PKG") or os.path.join(HERE, "..", "src"))
sys.path.insert(0, HERE)
os.environ.setdefault("EJ2K_NO_MEASURE", "1")
import cupy as cp                                                     # noqa: E402
from nvj_series import Nvml, Sampler, warm                            # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--ours", action="store_true")
    ap.add_argument("files", nargs="+")
    a = ap.parse_args()
    nvml = Nvml()
    res = []
    for p in a.files:
        data = open(p, "rb").read()
        r = dict(file=os.path.basename(p), bytes=len(data), mem_mib_before=nvml.sample()[1],
                 gpu_mem_total_mib=cp.cuda.runtime.memGetInfo()[1] >> 20)
        if a.ours:
            from exact_gpu_jpeg2000 import _decoder
            img = _decoder.decode_gpu(data)
            del img
            warm()
            ts = []
            p0 = time.process_time()
            with Sampler(nvml) as s:
                for _ in range(5):
                    cp.cuda.Device().synchronize()
                    t = time.perf_counter()
                    img = _decoder.decode_gpu(data)
                    cp.cuda.Device().synchronize()
                    ts.append(1e3 * (time.perf_counter() - t))
                    del img
            r.update(ours_ms=statistics.median(ts), ours_runs_ms=ts, process_cpu_s=time.process_time() - p0,
                     nvml=s.summary())
            cp.get_default_memory_pool().free_all_blocks()
        else:
            import nvjpeg2k
            h = nvjpeg2k.NvJpeg2k()
            L = h.lib
            comps = h.decode(data)
            del comps
            warm()
            acc = {"parse": 0.0, "decode": 0.0}

            class Wrap:
                def __init__(self, f, key):
                    self.f, self.key = f, key

                def __call__(self, *x):
                    acc[self.key] -= time.perf_counter()
                    v = self.f(*x)
                    acc[self.key] += time.perf_counter()
                    return v
            real = L.nvjpeg2kStreamParse, L.nvjpeg2kDecode
            L.nvjpeg2kStreamParse, L.nvjpeg2kDecode = Wrap(real[0], "parse"), Wrap(real[1], "decode")
            ts = []
            p0 = time.process_time()
            with Sampler(nvml) as s:
                for _ in range(5):
                    cp.cuda.Device().synchronize()
                    t = time.perf_counter()
                    comps = h.decode(data)
                    ts.append(1e3 * (time.perf_counter() - t))
                    del comps
            L.nvjpeg2kStreamParse, L.nvjpeg2kDecode = real
            r.update(nvj_ms=statistics.median(ts), nvj_runs_ms=ts, process_cpu_s=time.process_time() - p0,
                     split_ms_per_decode={k: 1e3 * v / 5 for k, v in acc.items()}, nvml=s.summary())
            h.close()
            cp.get_default_memory_pool().free_all_blocks()
        r["mem_mib_after"] = nvml.sample()[1]
        res.append(r)
        print(json.dumps(r), flush=True)
        json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
