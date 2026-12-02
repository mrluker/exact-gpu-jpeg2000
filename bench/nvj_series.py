"""nvJPEG2000 on series of small slices, checked: throughput on 1, 2, 4, 8 and 16 worker threads (each its own handle,
decode state, nvjpeg2k stream and non-blocking CUDA stream), one slice alone (median of 21, as bench.py times one file),
where one-thread time goes (parse / decode call / wait for the GPU, and process CPU time against wall time), and, during
every timed run, the SM clock, GPU memory in use and GPU utilisation sampled by NVML every 10 ms. Run in its own process
(nvJPEG2000's decoder states keep GPU memory after they are destroyed). --ours times this library's decode_batch on the
same series with the same sampling, in another process.

python bench/nvj_series.py --out <json> --dirs <dir>[,<dir>...] [--ours]"""
import argparse
import ctypes as C
import json
import os
import statistics
import sys
import threading
import time
import concurrent.futures as cf

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.environ.get("EJ2K_PKG") or os.path.join(HERE, "..", "src"))   # EJ2K_PKG: another copy
sys.path.insert(0, HERE)
os.environ.setdefault("EJ2K_NO_MEASURE", "1")
import cupy as cp                                                     # noqa: E402


class Nvml:
    class _Mem(C.Structure):
        _fields_ = [("total", C.c_ulonglong), ("free", C.c_ulonglong), ("used", C.c_ulonglong)]

    class _Util(C.Structure):
        _fields_ = [("gpu", C.c_uint), ("memory", C.c_uint)]

    def __init__(self):
        self.lib = C.CDLL("nvml.dll" if os.name == "nt" else "libnvidia-ml.so.1")
        self.lib.nvmlInit_v2()
        self.h = C.c_void_p()
        self.lib.nvmlDeviceGetHandleByIndex_v2(0, C.byref(self.h))

    def sample(self):
        c, m, u = C.c_uint(), self._Mem(), self._Util()
        self.lib.nvmlDeviceGetClockInfo(self.h, 1, C.byref(c))
        self.lib.nvmlDeviceGetMemoryInfo(self.h, C.byref(m))
        self.lib.nvmlDeviceGetUtilizationRates(self.h, C.byref(u))
        return c.value, m.used >> 20, u.gpu


class Sampler:
    """NVML every 10 ms while active: SM clock (MHz), memory used (MiB), utilisation (%)."""

    def __init__(self, nvml):
        self.nvml, self.rows, self.on = nvml, [], False

    def __enter__(self):
        self.rows, self.on = [], True
        self.t = threading.Thread(target=self._run, daemon=True)
        self.t.start()
        return self

    def _run(self):
        while self.on:
            self.rows.append(self.nvml.sample())
            time.sleep(0.01)

    def __exit__(self, *a):
        self.on = False
        self.t.join()

    def summary(self):
        if not self.rows:
            return {}
        clk = [r[0] for r in self.rows]
        return dict(samples=len(self.rows), sm_mhz_min=min(clk), sm_mhz_median=statistics.median(clk),
                    mem_mib_max=max(r[1] for r in self.rows), util_median=statistics.median(r[2] for r in self.rows))


def warm(ms=300):
    x = cp.ones(1 << 22, cp.float32)
    t = time.perf_counter()
    while 1e3 * (time.perf_counter() - t) < ms:
        x *= 1.0000001
    cp.cuda.Device().synchronize()


def timed(fn, k=3):
    fn()
    ts = []
    for _ in range(k):
        cp.cuda.Device().synchronize()
        t = time.perf_counter()
        fn()
        cp.cuda.Device().synchronize()
        ts.append(time.perf_counter() - t)
    return statistics.median(ts)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--dirs", required=True)
    ap.add_argument("--ours", action="store_true")
    ap.add_argument("--threads", default="1,2,4,8,16")
    a = ap.parse_args()
    nvml = Nvml()
    res = []
    for d in a.dirs.split(","):
        names = sorted(n for n in os.listdir(d) if n.endswith(".j2k"))
        datas = [open(os.path.join(d, n), "rb").read() for n in names]
        n = len(datas)
        mid = datas[n // 2]
        r = dict(dir=os.path.relpath(d, os.path.dirname(os.path.dirname(d))).replace("\\", "/"), slices=n,
                 mem_mib_before=nvml.sample()[1])
        if a.ours:
            import exact_gpu_jpeg2000 as ej2k
            from exact_gpu_jpeg2000 import _decoder
            ej2k.decode_batch(datas)
            warm()
            with Sampler(nvml) as s:
                t = timed(lambda: ej2k.decode_batch(datas))
            r.update(ours_batch_ips=n / t, ours_batch_nvml=s.summary())
            warm()
            ts = []
            _decoder.decode_gpu(mid)
            for _ in range(21):
                cp.cuda.Device().synchronize()
                t0 = time.perf_counter()
                _decoder.decode_gpu(mid)
                cp.cuda.Device().synchronize()
                ts.append(1e3 * (time.perf_counter() - t0))
            r.update(ours_one_slice_ms=statistics.median(ts))
        else:
            import nvjpeg2k
            for nth in (int(x) for x in a.threads.split(",")):
                workers = [(nvjpeg2k.NvJpeg2k(), cp.cuda.Stream(non_blocking=True)) for _ in range(nth)]
                pool = cf.ThreadPoolExecutor(nth)

                def run(workers=workers, pool=pool, nth=nth):
                    def part(k):
                        h, st = workers[k]
                        return [h.decode(x, st) for x in datas[k::nth]]
                    return list(pool.map(part, range(nth)))
                warm()
                p0 = time.process_time()
                with Sampler(nvml) as s:
                    t = timed(run)
                cpu = (time.process_time() - p0) / 4                 # per timed() call: warm-up + 3 rounds
                r[f"nvj_{nth}_threads"] = dict(ips=n / t, wall_s=t, process_cpu_s=cpu, nvml=s.summary())
                pool.shutdown()
                for h, _st in workers:
                    h.close()
            # one slice alone, and where one thread's time goes
            h = nvjpeg2k.NvJpeg2k()
            L = h.lib
            h.decode(mid)
            warm()
            ts = []
            for _ in range(21):
                cp.cuda.Device().synchronize()
                t0 = time.perf_counter()
                h.decode(mid)
                ts.append(1e3 * (time.perf_counter() - t0))
            r.update(nvj_one_slice_ms=statistics.median(ts))
            parse = dec = wait = 0.0
            real_parse, real_dec = L.nvjpeg2kStreamParse, L.nvjpeg2kDecode

            class Wrap:                      # time the two calls inside NvJpeg2k.decode
                def __init__(self, f, key):
                    self.f, self.key = f, key
                    self.restype = f.restype

                def __call__(self, *x):
                    nonlocal_t[self.key] -= time.perf_counter()
                    v = self.f(*x)
                    nonlocal_t[self.key] += time.perf_counter()
                    return v
            nonlocal_t = {"parse": 0.0, "decode": 0.0}
            L.nvjpeg2kStreamParse, L.nvjpeg2kDecode = Wrap(real_parse, "parse"), Wrap(real_dec, "decode")
            cp.cuda.Device().synchronize()
            t0 = time.perf_counter()
            for x in datas:
                h.decode(x)
            wall = time.perf_counter() - t0
            L.nvjpeg2kStreamParse, L.nvjpeg2kDecode = real_parse, real_dec
            parse, dec = nonlocal_t["parse"], nonlocal_t["decode"]
            wait = wall - parse - dec
            r.update(nvj_one_thread_split_ms_per_slice=dict(parse=1e3 * parse / n, decode_call=1e3 * dec / n,
                                                            rest_incl_wait=1e3 * wait / n, total=1e3 * wall / n))
            h.close()
        r["mem_mib_after"] = nvml.sample()[1]
        res.append(r)
        print(json.dumps(r), flush=True)
        json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
