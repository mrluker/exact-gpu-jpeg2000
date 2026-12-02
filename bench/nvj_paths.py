"""nvJPEG2000's decode paths, timed side by side, to find its best on each file.

python bench/nvj_paths.py --out <json> [--threads 2,4,8] [--runs 5] <file> [<file> ...]

Paths (nvJPEG2000 0.12, one handle from nvjpeg2kCreateSimple; every path parses the codestream with
nvjpeg2kStreamParse straight from the caller's bytes, no copy, inside the timed region):
  decode        nvjpeg2kDecode on one decode state (what bench/nvjpeg2k.py and the other benchmarks call)
  decode_image  nvjpeg2kDecodeImage with a decode-parameters object (no area, no component list, planar output)
  tiles_1       nvjpeg2kDecodeTile for each tile in turn, one decode state, one CUDA stream, written in place into
                the whole image's buffers (each tile's pointers offset into them, the image's pitch)
  tiles_<n>     the same with n worker threads, each with its own decode state and non-blocking CUDA stream
                (the parsed stream handle is shared, read only), tiles handed out in raster order
Each path: one warm-up decode, then the median of --runs, from the bytes in host memory to every sample in GPU
memory (synchronised). Every path's samples are compared with OpenJPEG 2.5.4's (identical, or the largest
difference), so a fast path that decodes wrongly is visible.
"""
import argparse
import ctypes as C
import json
import os
import statistics
import sys
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "src"))
import cupy as cp                                          # noqa: E402
import numpy as np                                         # noqa: E402

import nvjpeg2k as nv                                      # noqa: E402
from exact_gpu_jpeg2000 import _openjpeg                   # noqa: E402


class Paths(nv.NvJpeg2k):
    def __init__(self):
        super().__init__()
        L = self.lib
        for f in ("nvjpeg2kDecodeImage", "nvjpeg2kDecodeTile", "nvjpeg2kDecodeParamsCreate",
                  "nvjpeg2kDecodeParamsDestroy", "nvjpeg2kStreamGetTileComponentDim"):
            getattr(L, f).restype = C.c_int
        self.params = C.c_void_p()
        self._check(L.nvjpeg2kDecodeParamsCreate(C.byref(self.params)), "params")
        self.workers = []                                  # (decode state, cupy stream) per worker thread

    def close(self):
        """Free the worker decode states and the decode parameters, then the handle, state and stream."""
        cp.cuda.Device().synchronize()
        for st, _s in self.workers:
            self.lib.nvjpeg2kDecodeStateDestroy(st)
        self.workers = []
        if self.params is not None and self.params.value:
            self.lib.nvjpeg2kDecodeParamsDestroy(self.params)
            self.params = None
        super().close()

    def worker_states(self, n):
        while len(self.workers) < n:
            st = C.c_void_p()
            self._check(self.lib.nvjpeg2kDecodeStateCreate(self.handle, C.byref(st)), "state")
            self.workers.append((st, cp.cuda.Stream(non_blocking=True)))
        return self.workers[:n]

    def parse(self, data):
        self._check(self.lib.nvjpeg2kStreamParse(self.handle, C.c_char_p(data), C.c_size_t(len(data)), 0, 0,
                                                 self.stream), "parse")
        info = nv._Info()
        self._check(self.lib.nvjpeg2kStreamGetImageInfo(self.stream, C.byref(info)), "info")
        comps = []
        for i in range(info.num_components):
            ci = nv._CInfo()
            self._check(self.lib.nvjpeg2kStreamGetImageComponentInfo(self.stream, C.byref(ci), i), "cinfo")
            comps.append(ci)
        return info, comps

    @staticmethod
    def alloc(comps):
        arrs, types = [], set()
        for ci in comps:
            if ci.precision <= 8:
                dt, ty = cp.uint8, 0
            elif ci.sgn:
                dt, ty = cp.int16, 2
            else:
                dt, ty = cp.uint16, 1
            types.add(ty)
            arrs.append(cp.empty((ci.component_height, ci.component_width), dtype=dt))
        if len(types) != 1:
            raise RuntimeError("components of different sample types")
        return arrs, types.pop()

    def image(self, arrs, ty, offsets=None):
        n = len(arrs)
        ptrs, pitches = (C.c_void_p * n)(), (C.c_size_t * n)()
        for i, a in enumerate(arrs):
            oy, ox = offsets[i] if offsets else (0, 0)
            ptrs[i] = a.data.ptr + (oy * a.shape[1] + ox) * a.itemsize
            pitches[i] = a.shape[1] * a.itemsize
        return nv._Image(ptrs, pitches, ty, n)

    def tile_offsets(self, info, ncomp):
        """Per tile, per component: (y, x) of the tile's first sample in the component (tiles partition it)."""
        L = self.lib
        out = []
        for c in range(ncomp):
            ws, hs = [], []
            for tx in range(info.num_tiles_x):
                w, h = C.c_uint32(), C.c_uint32()
                self._check(L.nvjpeg2kStreamGetTileComponentDim(self.stream, c, tx, C.byref(w), C.byref(h)), "dim")
                ws.append(w.value)
            for ty in range(info.num_tiles_y):
                w, h = C.c_uint32(), C.c_uint32()
                self._check(L.nvjpeg2kStreamGetTileComponentDim(self.stream, c, ty * info.num_tiles_x, C.byref(w),
                                                                C.byref(h)), "dim")
                hs.append(h.value)
            xs, ys = np.concatenate([[0], np.cumsum(ws)[:-1]]), np.concatenate([[0], np.cumsum(hs)[:-1]])
            out.append([(int(ys[t // info.num_tiles_x]), int(xs[t % info.num_tiles_x]))
                        for t in range(info.num_tiles_x * info.num_tiles_y)])
        return [[out[c][t] for c in range(ncomp)] for t in range(info.num_tiles_x * info.num_tiles_y)]

    def run(self, path, data, nthreads=1):
        info, comps = self.parse(data)
        arrs, ty = self.alloc(comps)
        L = self.lib
        if path == "decode":
            img = self.image(arrs, ty)
            self._check(L.nvjpeg2kDecode(self.handle, self.state, self.stream, C.byref(img), None), "decode")
        elif path == "decode_image":
            img = self.image(arrs, ty)
            self._check(L.nvjpeg2kDecodeImage(self.handle, self.state, self.stream, self.params, C.byref(img), None),
                        "decode_image")
        else:
            offs = self.tile_offsets(info, len(arrs))
            ntiles = len(offs)
            workers = self.worker_states(nthreads)
            nxt, lock, errs = [0], threading.Lock(), []

            def work(st, s):
                while True:
                    with lock:
                        t = nxt[0]
                        nxt[0] += 1
                    if t >= ntiles:
                        break
                    img = self.image(arrs, ty, offs[t])
                    rc = L.nvjpeg2kDecodeTile(self.handle, st, self.stream, self.params, t, 0, C.byref(img),
                                              C.c_void_p(s.ptr))
                    if rc:
                        errs.append(rc)
                        break
                    s.synchronize()                      # the state may be reused only after its decode finished
            if nthreads == 1:
                work(*workers[0])
            else:
                ts = [threading.Thread(target=work, args=w) for w in workers]
                for t in ts:
                    t.start()
                for t in ts:
                    t.join()
            if errs:
                raise RuntimeError(f"nvJPEG2000 decode_tile: status {errs[0]}")
        cp.cuda.Device().synchronize()
        return arrs, info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--threads", default="2,4,8")
    ap.add_argument("--runs", type=int, default=5)
    ap.add_argument("files", nargs="+")
    a = ap.parse_args()
    p = Paths()
    paths = [("decode", 1), ("decode_image", 1), ("tiles_1", 1)] + [(f"tiles_{n}", int(n))
                                                                   for n in a.threads.split(",")]
    out = dict(nvjpeg2k=p.version(), runs=a.runs, gpu=cp.cuda.runtime.getDeviceProperties(0)["name"].decode(),
               files=[])
    for f in a.files:
        data = open(f, "rb").read()
        ref = _openjpeg.decode(data)
        rec = dict(file=f, bytes=len(data), paths={})
        for name, n in paths:
            try:
                arrs, info = p.run(name, data, n)
                diff = max(int(np.abs(np.asarray(r, np.int64) - a_.get().astype(np.int64)).max())
                           for r, a_ in zip(ref.comps, arrs))
                arrs = None
                ts = []
                for _ in range(a.runs):
                    cp.cuda.Device().synchronize()
                    t0 = time.perf_counter()
                    arrs, _i = p.run(name, data, n)
                    ts.append(1e3 * (time.perf_counter() - t0))
                    arrs = None
                rec["tiles"] = info.num_tiles_x * info.num_tiles_y
                rec["paths"][name] = dict(ms=statistics.median(ts), runs_ms=ts, identical=diff == 0, max_diff=diff)
            except Exception as e:                       # noqa: BLE001
                rec["paths"][name] = dict(error=str(e))
            cp.get_default_memory_pool().free_all_blocks()
        best = min(((k, v["ms"]) for k, v in rec["paths"].items() if "ms" in v), key=lambda kv: kv[1], default=None)
        rec["best"] = best[0] if best else None
        print(os.path.basename(f), rec.get("tiles"), {k: (round(v["ms"], 1) if "ms" in v else v["error"][:40])
                                                      for k, v in rec["paths"].items()}, "best", rec["best"], flush=True)
        out["files"].append(rec)
        json.dump(out, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
