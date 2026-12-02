"""Where the time of one GPU decode goes: ours stage by stage, nvJPEG2000 by API call (step 4, 2026-11-29).

python stage_profile.py ours <out.json> <file> [<file> ...]
python stage_profile.py nvj  <out.json> <file> [<file> ...]      (its own process, apart from this library's GPU memory)

ours: (1) the plain decode_gpu time as bench.py measures it (result in GPU memory, synchronised; median of 7 after
a warm-up); (2) a profiled decode (median of 5), the library untouched, its functions wrapped from here:
  - CPU functions timed with perf_counter: codestream parse, layout (cached after the first file of a layout),
    the rest of prepare, the native Tier-2 helper, the native gather;
  - every RawKernel launch: device synchronised before, CUDA events around it, synchronised after, so each kernel's
    GPU time is exact (no queued-launch artefacts) and the CPU time between launches is visible;
  - _decoder.PROFILE section marks (synchronised wall time per section);
  - the download of the components to host memory, timed apart (bench.py does not include it).
  The profiled total is larger than the plain one by the synchronisations.
nvj: plain time (median of 7) and the same with every nvjpeg2k* call timed on the CPU (parse, decode call), the
remainder being the wait for its GPU work. Kernel-level times for nvJPEG2000 need CUPTI (not installed).
"""
import json
import os
import statistics
import sys
import time

REPO = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, REPO + "/src")
sys.path.insert(0, REPO + "/bench")
os.environ.setdefault("EJ2K_NO_MEASURE", "1")
import cupy as cp                                          # noqa: E402

P = time.perf_counter


def med(xs):
    return statistics.median(xs) if xs else 0.0


def ours(files):
    from exact_gpu_jpeg2000 import _decoder, _native
    from exact_gpu_jpeg2000 import _codestream as csp
    rec = {}                                   # name -> list of seconds (this decode)
    kern = {}                                  # kernel -> (gpu s list, wall s list) this decode

    def add(d, k, v):
        d.setdefault(k, []).append(v)

    def wrap_cpu(obj, name, label):
        f = getattr(obj, name)

        def w(*a, **k):
            t0 = P()
            try:
                return f(*a, **k)
            finally:
                add(rec, label, P() - t0)
        setattr(obj, name, w)

    wrap_cpu(csp, "parse", "cpu: codestream parse")
    wrap_cpu(_decoder, "_layout", "cpu: layout (geometry, packet order)")
    wrap_cpu(_decoder, "prepare", "cpu: prepare (all)")
    wrap_cpu(_native, "t2_decode", "cpu: Tier-2 (native helper)")
    wrap_cpu(_native, "gather", "cpu: gather (native helper)")

    real_module = _decoder._module

    class K:
        def __init__(self, fn, name):
            self.fn, self.name = fn, name

        def __call__(self, *a, **k):
            if not prof_on[0]:
                return self.fn(*a, **k)
            cp.cuda.Device().synchronize()
            e0, e1 = cp.cuda.Event(), cp.cuda.Event()
            t0 = P()
            e0.record()
            self.fn(*a, **k)
            e1.record()
            e1.synchronize()
            t1 = P()
            g = kern.setdefault(self.name, ([], []))
            g[0].append(1e-3 * cp.cuda.get_elapsed_time(e0, e1))
            g[1].append(t1 - t0)

    class M:
        def __init__(self, m):
            self.m = m

        def get_function(self, name):
            return K(self.m.get_function(name), name)

        def __getattr__(self, name):            # get_global and the rest go to the real module
            return getattr(self.m, name)

    prof_on = [False]
    _decoder._module = lambda: M(real_module())
    out = []
    for p in files:
        data = open(p, "rb").read()
        pool = cp.get_default_memory_pool()
        pool.free_all_blocks()
        for _ in range(2):
            img = _decoder.decode_gpu(data)
        cp.cuda.Device().synchronize()
        plain = []
        for _ in range(7):
            img = None
            cp.cuda.Device().synchronize()
            t0 = P()
            img = _decoder.decode_gpu(data)
            cp.cuda.Device().synchronize()
            plain.append(P() - t0)
        runs = []
        for _ in range(5):
            img = None
            rec.clear()
            kern.clear()
            _decoder.PROFILE = {}
            prof_on[0] = True
            cp.cuda.Device().synchronize()
            t0 = P()
            img = _decoder.decode_gpu(data)
            cp.cuda.Device().synchronize()
            tot = P() - t0
            prof_on[0] = False
            secs = {k: sum(v) for k, v in _decoder.PROFILE.items()}
            _decoder.PROFILE = None
            t0 = P()
            host = [c.get() for c in img.components]
            dl = P() - t0
            runs.append(dict(total=tot, sections=secs, cpu={k: sum(v) for k, v in rec.items()},
                             kernels={k: dict(gpu=sum(v[0]), wall=sum(v[1]), n=len(v[0])) for k, v in kern.items()},
                             download=dl, download_bytes=int(sum(h.nbytes for h in host))))
            del host
        # median per key over runs
        def mk(get):
            return med([get(r) for r in runs])
        res = dict(file=p, bytes=len(data), mp=(img.x1 - img.x0) * (img.y1 - img.y0) / 1e6,
                   plain_ms=1e3 * med(plain), plain_min_ms=1e3 * min(plain),
                   profiled_ms=1e3 * mk(lambda r: r["total"]),
                   download_ms=1e3 * mk(lambda r: r["download"]), download_bytes=runs[0]["download_bytes"],
                   sections_ms={k: 1e3 * mk(lambda r, k=k: r["sections"].get(k, 0)) for k in runs[0]["sections"]},
                   cpu_ms={k: 1e3 * mk(lambda r, k=k: r["cpu"].get(k, 0)) for k in runs[0]["cpu"]},
                   kernels_ms={k: dict(gpu=1e3 * mk(lambda r, k=k: r["kernels"][k]["gpu"]),
                                       wall=1e3 * mk(lambda r, k=k: r["kernels"][k]["wall"]),
                                       n=runs[0]["kernels"][k]["n"]) for k in runs[0]["kernels"]})
        img = None
        out.append(res)
        print(json.dumps(res, indent=1), flush=True)
    return out


def nvj(files):
    import ctypes as C
    import nvjpeg2k
    calls = {}

    class LP:
        def __init__(self, lib):
            self.lib = lib

        def __getattr__(self, n):
            f = getattr(self.lib, n)
            if not n.startswith("nvjpeg2k"):
                return f

            def w(*a):
                t0 = P()
                r = f(*a)
                calls.setdefault(n, []).append(P() - t0)
                return r
            return w
    out = []
    for p in files:
        data = open(p, "rb").read()
        cp.get_default_memory_pool().free_all_blocks()
        nv = nvjpeg2k.NvJpeg2k()
        try:
            for _ in range(2):
                comps = nv.decode(data)
            plain = []
            for _ in range(7):
                comps = None
                cp.cuda.Device().synchronize()
                t0 = P()
                comps = nv.decode(data)
                plain.append(P() - t0)
            real = nv.lib
            nv.lib = LP(real)
            runs = []
            for _ in range(5):
                comps = None
                calls.clear()
                cp.cuda.Device().synchronize()
                t0 = P()
                comps = nv.decode(data)
                tot = P() - t0
                runs.append(dict(total=tot, calls={k: sum(v) for k, v in calls.items()}))
            nv.lib = real
            t0 = P()
            host = [c.get() for c in comps]
            dl = P() - t0
            res = dict(file=p, bytes=len(data), plain_ms=1e3 * med(plain), plain_min_ms=1e3 * min(plain),
                       profiled_ms=1e3 * med([r["total"] for r in runs]), download_ms=1e3 * dl,
                       download_bytes=int(sum(h.nbytes for h in host)),
                       calls_ms={k: 1e3 * med([r["calls"].get(k, 0) for r in runs]) for k in runs[0]["calls"]})
            out.append(res)
            print(json.dumps(res, indent=1), flush=True)
            comps = host = None
        finally:
            nv.close()
    return out


if __name__ == "__main__":
    mode, dst, files = sys.argv[1], sys.argv[2], sys.argv[3:]
    props = cp.cuda.runtime.getDeviceProperties(0)
    r = {"mode": mode, "gpu": props["name"].decode(), "date": time.strftime("%Y-%m-%d %H:%M"),
         "files": ours(files) if mode == "ours" else nvj(files)}
    json.dump(r, open(dst, "w"), indent=1)
