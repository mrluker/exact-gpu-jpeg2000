"""All bands of one Sentinel-2 product at once (images of different sizes): seconds for the whole set.

python bench/tile_batch.py --out <json> --dir <folder of one product's .jp2 files> [--decoders ours|nvjpeg2000]

ours: every band in one decode_batch call (the library groups them by its GPU memory budget), and decode_gpu on each
band in turn; OpenJPEG: a pool of all CPU threads with one band and one OpenJPEG thread each, and all threads on each
band in turn. nvjpeg2000 (its own process, as in batch_bench.py): the bands spread over 1, 2 and 4 worker threads, each
with its own handle, decode state and non-blocking stream (nvjpeg2kDecode per band); and the bands in turn, each
decoded tile by tile on each thread count of --nvj-tile-threads (default 16,24,32) with their own decode states and
streams (nvjpeg2kDecodeTile, bench/nvj_paths.py: its fastest path on multi-tile bands). Median of 3 rounds after a warm-up round, from the bytes in
host memory to the samples (GPU memory for the GPU decoders, host memory for OpenJPEG). Every band this library decodes
is compared with OpenJPEG's samples. NVML samples (SM clock, GPU memory, utilisation) during the timed rounds.
"""
import argparse
import concurrent.futures as cf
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


def rounds(fn, k=3):
    fn()
    cp.cuda.Device().synchronize()
    ts = []
    for _ in range(k):
        cp.cuda.Device().synchronize()
        t = time.perf_counter()
        fn()
        cp.cuda.Device().synchronize()
        ts.append(time.perf_counter() - t)
    return statistics.median(ts), ts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--dir", required=True, action="append", help="a folder of the product (repeat for several)")
    ap.add_argument("--decoders", default="ours", choices=["ours", "nvjpeg2000"])
    ap.add_argument("--quick", action="store_true", help="ours only: skip the identity check and OpenJPEG's timings")
    ap.add_argument("--skip-openjpeg", action="store_true", help="ours only: keep the identity check, skip OpenJPEG's timings")
    ap.add_argument("--chunk", type=int, default=0,
                    help="decode_batch on chunks of this many files (0: all at once), for sets larger than GPU memory")
    ap.add_argument("--to-host", action="store_true", help="ours: decode_batch / decode with to_host=True (NumPy results)")
    ap.add_argument("--nvj-tile-threads", default="16,24,32",
                    help="nvjpeg2000: the thread counts of the tile-by-tile path (nvjpeg2kDecodeTile)")
    a = ap.parse_args()
    nvml = Nvml()
    paths = sorted(os.path.join(d, n) for d in a.dir for n in os.listdir(d) if n.endswith((".jp2", ".j2k")))
    names = [os.path.basename(p) for p in paths]
    datas = [open(p, "rb").read() for p in paths]
    r = dict(dir="+".join(os.path.basename(os.path.normpath(d)) for d in a.dir), files=names, bytes=sum(len(d) for d in datas),
             cpu_threads=os.cpu_count(), chunk=a.chunk, to_host=a.to_host)
    chunks = [datas[i:i + a.chunk] for i in range(0, len(datas), a.chunk)] if a.chunk else [datas]

    def drop(fn, xs):                          # decode each and let the result go (memory stays bounded)
        for x in xs:
            out = fn(x)
            del out
    if a.decoders == "ours":
        import exact_gpu_jpeg2000 as ej2k
        from exact_gpu_jpeg2000 import _decoder, _openjpeg
        if not a.quick:
            r["identical"], r["routes"] = [], []
            for c in chunks:                       # chunk by chunk: OpenJPEG's references and ours, then let go
                imgs = ej2k.decode_batch(c, to_host=a.to_host)
                for d, img in zip(c, imgs):
                    ref = _openjpeg.decode(d, threads=os.cpu_count())
                    r["identical"].append(all(np.array_equal(x.get() if hasattr(x, "get") else x, y)
                                              for x, y in zip(img.components, ref.comps)))
                    r["routes"].append(img.path)
                    del ref
                del imgs, img
                cp.get_default_memory_pool().free_all_blocks()
        import gc
        gc.collect()                               # (cyclic garbage would otherwise hold GPU arrays for a while)
        cp.get_default_memory_pool().free_all_blocks()
        r["gpu_mb_in_use_before_timing"] = cp.get_default_memory_pool().used_bytes() / 2 ** 20
        warm()
        with Sampler(nvml) as s:
            t, ts = rounds(lambda: drop(lambda c: ej2k.decode_batch(c, to_host=a.to_host), chunks))
        r.update(ours_batch_s=t, ours_batch_rounds=ts, ours_batch_nvml=s.summary())
        cp.get_default_memory_pool().free_all_blocks()
        warm()
        with Sampler(nvml) as s:
            t, ts = rounds(lambda: drop(lambda d: ej2k.decode(d, to_host=a.to_host), datas))   # one by one: decode()'s route
        r.update(ours_each_s=t, ours_each_nvml=s.summary())
        r["batch_not_slower"] = r["ours_batch_s"] <= 1.05 * r["ours_each_s"]      # decode_batch vs the same files one by one
        cp.get_default_memory_pool().free_all_blocks()
        if a.quick or a.skip_openjpeg:
            print(json.dumps(r), flush=True)
            json.dump(r, open(a.out, "w"), indent=1)
            return
        pool = cf.ThreadPoolExecutor(os.cpu_count())
        t, ts = rounds(lambda: list(pool.map(lambda d: _openjpeg.decode(d, threads=1) and None, datas)), k=1)
        r["openjpeg_pool_s"] = t
        t, ts = rounds(lambda: drop(lambda d: _openjpeg.decode(d, threads=os.cpu_count()), datas), k=1)
        r["openjpeg_all_threads_each_s"] = t
    else:
        import nvjpeg2k
        for nth in (1, 2, 4):
            workers = [(nvjpeg2k.NvJpeg2k(), cp.cuda.Stream(non_blocking=True)) for _ in range(nth)]
            tp = cf.ThreadPoolExecutor(nth)

            def run(workers=workers, tp=tp, nth=nth):
                def part(k):
                    h, st = workers[k]
                    drop(lambda x: h.decode(x, st), datas[k::nth])
                return list(tp.map(part, range(nth)))
            warm()
            with Sampler(nvml) as s:
                t, ts = rounds(run)
            r[f"nvj_{nth}_threads"] = dict(s=t, rounds=ts, nvml=s.summary())
            tp.shutdown()
            for h, _st in workers:
                h.close()
            cp.get_default_memory_pool().free_all_blocks()
        import nvj_paths
        p = nvj_paths.Paths()

        for nth in (int(x) for x in a.nvj_tile_threads.split(",") if x):
            def tiles(nth=nth):
                for d in datas:
                    p.run(f"tiles_{nth}", d, nth)
            warm()
            with Sampler(nvml) as s:
                t, ts = rounds(tiles)
            r[f"nvj_tile{nth}_threads"] = dict(s=t, rounds=ts, nvml=s.summary(),
                                               how=f"bands in turn, each tile by tile on {nth} threads (nvjpeg2kDecodeTile)")
        p.close()
    print(json.dumps(r), flush=True)
    json.dump(r, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
