"""GPU timeline of one decode of this library through NVIDIA CUPTI's activity API (ctypes; step 4, 2026-11-29).
Timing only, and only of this library's own kernels: it does not trace other libraries.

python cupti_trace.py ours <out.json> <file> [<file> ...]

CUPTI is NVIDIA's nvidia-cuda-cupti-cu12 wheel, unpacked, loaded by
its full path (EJ2K_CUPTI); nothing is installed or put on PATH. Records: every kernel (CONCURRENT_KERNEL), memcpy and memset,
with GPU start/end timestamps. Each traced decode is framed by cuptiGetTimestamp (the same clock) just before the
call and just after the device synchronises, so the frame is the wall time of the decode on the GPU's clock:
  - per kernel name: launches, summed GPU time;
  - copies by direction (bytes, time), memsets;
  - GPU busy = the union of all record intervals; idle = frame - busy (CPU work, launch latency, gaps);
  - lead = frame start to the first record (host work before the GPU starts), tail = last record to frame end.
After 2 warm-up decodes, 5 traced decodes; medians per key.
"""
import ctypes as C
import json
import os
import statistics
import sys
import time

REPO = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, REPO + "/src")
sys.path.insert(0, REPO + "/bench")
os.environ.setdefault("EJ2K_NO_MEASURE", "1")
# NVIDIA CUPTI (the nvidia-cuda-cupti-cu12 wheel; not a dependency of the library), loaded by full path
def _find_cupti():
    """$EJ2K_CUPTI (the library file), else the library in the pip wheel's folder in site-packages, else its name."""
    env = os.environ.get("EJ2K_CUPTI")
    if env:
        return env
    import glob
    import site
    pat = "cupti64_*.dll" if os.name == "nt" else "libcupti.so*"
    for sp in site.getsitepackages() + [site.getusersitepackages()]:
        for sub in ("bin", "lib"):
            hit = sorted(glob.glob(os.path.join(sp, "nvidia", "cuda_cupti", sub, pat)))
            if hit:
                return hit[-1]
    return "cupti64.dll" if os.name == "nt" else "libcupti.so"


CUPTI = _find_cupti()

K_MEMCPY, K_MEMSET, K_CKERNEL = 1, 2, 10
COPY = {1: "HtoD", 2: "DtoH", 8: "DtoD", 9: "HtoH", 10: "PtoP"}
BUF = 8 << 20


class Cupti:
    def __init__(self):
        self.L = C.CDLL(CUPTI)
        self.L.cuptiActivityGetNextRecord.argtypes = [C.c_void_p, C.c_size_t, C.POINTER(C.c_void_p)]
        self.L.cuptiGetTimestamp.argtypes = [C.POINTER(C.c_uint64)]
        self.bufs = {}
        self.recs = []
        REQ = C.CFUNCTYPE(None, C.POINTER(C.c_void_p), C.POINTER(C.c_size_t), C.POINTER(C.c_size_t))
        DONE = C.CFUNCTYPE(None, C.c_void_p, C.c_uint32, C.c_void_p, C.c_size_t, C.c_size_t)

        def req(pbuf, psize, pmax):
            b = (C.c_uint8 * (BUF + 8))()
            addr = (C.addressof(b) + 7) & ~7
            self.bufs[addr] = b
            pbuf[0] = addr
            psize[0] = BUF
            pmax[0] = 0

        def done(ctx, sid, buf, size, valid):
            rec = C.c_void_p(None)
            while valid and self.L.cuptiActivityGetNextRecord(buf, valid, C.byref(rec)) == 0:
                self.recs.append(self._parse(rec.value))
            self.bufs.pop(buf, None)
        self._req, self._done = REQ(req), DONE(done)          # keep the callbacks alive
        self._ok(self.L.cuptiActivityRegisterCallbacks(self._req, self._done), "register")
        for k in (K_CKERNEL, K_MEMCPY, K_MEMSET):
            self._ok(self.L.cuptiActivityEnable(k), f"enable {k}")

    @staticmethod
    def _ok(st, what):
        if st != 0:
            raise RuntimeError(f"CUPTI {what}: status {st}")

    @staticmethod
    def _parse(a):
        u32 = lambda o: C.c_uint32.from_address(a + o).value      # noqa: E731
        u64 = lambda o: C.c_uint64.from_address(a + o).value      # noqa: E731
        kind = u32(0)
        if kind == K_CKERNEL:                     # CUpti_ActivityKernel9 (pack 1): start 16, end 24, name 104
            name = C.c_char_p(u64(104)).value
            return dict(kind="kernel", start=u64(16), end=u64(24), stream=u32(48),
                        grid=(u32(52), u32(56), u32(60)), block=(u32(64), u32(68), u32(72)),
                        name=(name or b"?").decode("ascii", "replace"))
        if kind == K_MEMCPY:                      # CUpti_ActivityMemcpy6: copyKind 4, bytes 8, start 16, end 24
            return dict(kind="memcpy", copy=COPY.get(C.c_uint8.from_address(a + 4).value, "other"), bytes=u64(8),
                        start=u64(16), end=u64(24), stream=u32(40))
        if kind == K_MEMSET:                      # CUpti_ActivityMemset4: bytes 8, start 16, end 24
            return dict(kind="memset", bytes=u64(8), start=u64(16), end=u64(24), stream=u32(40))
        return dict(kind=f"kind{kind}", start=0, end=0)

    def now(self):
        t = C.c_uint64()
        self._ok(self.L.cuptiGetTimestamp(C.byref(t)), "timestamp")
        return t.value

    def flush(self):
        self._ok(self.L.cuptiActivityFlushAll(1), "flush")


def short(n):
    """A readable kernel name: the qualified function name read from an Itanium-mangled symbol (_ZN 3abc 4defg E
    -> abc::defg; template arguments and parameters dropped), or the name as given (extern "C" kernels)."""
    if not n.startswith("_Z"):
        return n.split("(")[0]
    s, i, parts = n, 2, []
    if s[i:i + 1] == "L":
        i += 1
    nested = s[i:i + 1] == "N"
    if nested:
        i += 1
        while i < len(s) and s[i] in "rVK":
            i += 1
    while i < len(s):
        if s[i].isdigit():
            j = i
            while j < len(s) and s[j].isdigit():
                j += 1
            ln = int(s[i:j])
            parts.append(s[j:j + ln])
            i = j + ln
            if not nested:
                break
        elif s[i] == "I":                        # template arguments: skip to the matching E
            depth, i = 1, i + 1
            while i < len(s) and depth:
                if s[i] == "I":
                    depth += 1
                elif s[i] == "E":
                    depth -= 1
                elif s[i].isdigit():
                    j = i
                    while j < len(s) and s[j].isdigit():
                        j += 1
                    i = j + int(s[i:j]) - 1
                i += 1
        else:
            break
    return "::".join(parts) or n[:70]


def analyse(recs, t0, t1):
    rs = [r for r in recs if r["kind"] in ("kernel", "memcpy", "memset") and r["end"] > t0 and r["start"] < t1]
    rs.sort(key=lambda r: r["start"])
    busy, cur_s, cur_e = 0, None, None
    for r in rs:
        s, e = max(r["start"], t0), min(r["end"], t1)
        if cur_e is None or s > cur_e:
            if cur_e is not None:
                busy += cur_e - cur_s
            cur_s, cur_e = s, e
        else:
            cur_e = max(cur_e, e)
    if cur_e is not None:
        busy += cur_e - cur_s
    kern, copies = {}, {}
    for r in rs:
        if r["kind"] == "kernel":
            k = kern.setdefault(short(r["name"]), [0, 0])
            k[0] += 1
            k[1] += r["end"] - r["start"]
        else:
            key = r["copy"] if r["kind"] == "memcpy" else "memset"
            c = copies.setdefault(key, [0, 0, 0])
            c[0] += 1
            c[1] += r["bytes"]
            c[2] += r["end"] - r["start"]
    return dict(frame=t1 - t0, busy=busy, idle=t1 - t0 - busy,
                lead=(rs[0]["start"] - t0) if rs else 0, tail=(t1 - rs[-1]["end"]) if rs else 0,
                kernels=kern, copies=copies, n=len(rs))


def run(mode, files):
    import cupy as cp
    if mode != "ours":
        raise SystemExit("cupti_trace.py traces this library only: mode 'ours'")
    cu = Cupti()
    from exact_gpu_jpeg2000 import _decoder

    def dec(data):
        return _decoder.decode_gpu(data)
    out = []
    for p in files:
        data = open(p, "rb").read()
        cp.get_default_memory_pool().free_all_blocks()
        try:
            res = None
            for _ in range(2):
                res = dec(data)
            cp.cuda.Device().synchronize()
            cu.flush()
            cu.recs.clear()
            frames = []
            for _ in range(5):
                res = None
                cp.cuda.Device().synchronize()
                t0 = cu.now()
                w0 = time.perf_counter()
                res = dec(data)
                cp.cuda.Device().synchronize()
                w1 = time.perf_counter()
                t1 = cu.now()
                frames.append((t0, t1, w1 - w0))
            cu.flush()
            runs = [analyse(cu.recs, t0, t1) for t0, t1, _ in frames]
            cu.recs.clear()
            ms = lambda ns: ns / 1e6                           # noqa: E731
            med = statistics.median
            names = list(runs[0]["kernels"])
            r = dict(file=p, mode=mode, wall_ms=1e3 * med([f[2] for f in frames]),
                     frame_ms=ms(med([x["frame"] for x in runs])), busy_ms=ms(med([x["busy"] for x in runs])),
                     idle_ms=ms(med([x["idle"] for x in runs])), lead_ms=ms(med([x["lead"] for x in runs])),
                     tail_ms=ms(med([x["tail"] for x in runs])), records=runs[0]["n"],
                     kernels={k: dict(n=runs[0]["kernels"][k][0],
                                      ms=ms(med([x["kernels"].get(k, [0, 0])[1] for x in runs]))) for k in names},
                     copies={k: dict(n=v[0], bytes=v[1], ms=ms(med([x["copies"].get(k, [0, 0, 0])[2] for x in runs])))
                             for k, v in runs[0]["copies"].items()})
            out.append(r)
            print(json.dumps(r, indent=1), flush=True)
            res = None
        finally:
            cp.get_default_memory_pool().free_all_blocks()
    return out


if __name__ == "__main__":
    mode, dst, files = sys.argv[1], sys.argv[2], sys.argv[3:]
    import cupy as cp
    props = cp.cuda.runtime.getDeviceProperties(0)
    r = {"mode": mode, "gpu": props["name"].decode(), "date": time.strftime("%Y-%m-%d %H:%M"), "cupti": CUPTI,
         "files": run(mode, files)}
    json.dump(r, open(dst, "w"), indent=1)
