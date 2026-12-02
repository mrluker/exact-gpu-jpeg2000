"""Throughput with many images: decode_batch against OpenJPEG on all CPU threads and against nvJPEG2000.

python bench/batch_bench.py --out <json> --dirs <dir>[,<dir>...] [--batch 64] [--decoders ours|nvjpeg2000]

Each directory holds different images of one size (bench/make_batchset.py: crops of the 14 public photos). For
each: the n files (n = --batch) decoded as one call to decode_batch; one decode() call per image (GPU route,
cpu_below=0); OpenJPEG decoding the n files on a pool of all CPU threads (one image per thread, one OpenJPEG thread
each: its best throughput here); OpenJPEG with all threads on each image in turn; and nvJPEG2000, one call per
image (nvjpeg2k.h of version 0.12.0 declares no call that decodes more than one image), and nvJPEG2000 on 2, 4, 8
and 16 worker threads (--nvj-threads), each with its own handle, decode state and non-blocking CUDA stream, which is
how NVIDIA's samples decode many images. Images per second, from the bytes in host memory to the samples (GPU
memory for the GPU decoders, host memory for OpenJPEG), median of 3 rounds after a warm-up round. Every result of
this library is checked against OpenJPEG; nvJPEG2000's is compared too.

--decoders splits the run: this library and OpenJPEG are measured in one process (--decoders ours) and nvJPEG2000
in another (--decoders nvjpeg2000), so that GPU memory one decoder keeps between calls cannot push the other into
Windows' paging of GPU memory; bench/charts.py merges the two files.
"""
import argparse
import concurrent.futures as cf
import json
import os
import statistics
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
sys.path.insert(0, HERE)
os.environ.setdefault("EJ2K_NO_MEASURE", "1")
import numpy as np                                     # noqa: E402
import cupy as cp                                      # noqa: E402
import exact_gpu_jpeg2000 as ej2k                      # noqa: E402
from exact_gpu_jpeg2000 import _openjpeg               # noqa: E402


def rounds(fn, k=3):
    fn()
    cp.cuda.Device().synchronize()
    ts = []
    for _ in range(k):
        t0 = time.perf_counter()
        fn()
        cp.cuda.Device().synchronize()
        ts.append(time.perf_counter() - t0)
    return statistics.median(ts)


def same(comps, ref):
    mx = 0
    for c, r in zip(comps, ref):
        c = c.get() if hasattr(c, "get") else np.asarray(c)
        if c.shape != r.shape:
            return False, None
        mx = max(mx, int(np.abs(c.astype(np.int64) - r.astype(np.int64)).max()))
    return mx == 0, mx


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--dirs", required=True)
    ap.add_argument("--decoders", choices=["all", "ours", "nvjpeg2000"], default="all")
    ap.add_argument("--nvj-threads", default="2,4,8,16", help="nvJPEG2000's worker thread counts")
    a = ap.parse_args()
    threads = os.cpu_count() or 1
    pool = cf.ThreadPoolExecutor(threads)
    nvj = None
    if a.decoders != "ours":
        try:
            import nvjpeg2k
            nvj = nvjpeg2k.NvJpeg2k()
        except Exception as e:                         # noqa: BLE001
            print("nvJPEG2000 unavailable:", e)
    res = []
    for d in a.dirs.split(","):
        names = sorted(n for n in os.listdir(d) if n.endswith(".j2k"))[:a.batch]
        datas = [open(os.path.join(d, n), "rb").read() for n in names]
        n = len(datas)
        refs = [_openjpeg.decode(x) for x in datas]
        r0 = refs[0]
        px = (r0.x1 - r0.x0) * (r0.y1 - r0.y0)
        nbytes = sum(len(x) for x in datas)
        r = dict(dir=os.path.relpath(d, os.path.dirname(os.path.dirname(d))).replace("\\", "/"), mp=px / 1e6,
                 batch=n, mean_bytes=nbytes / n, bpp=8 * nbytes / (n * px), cpu_threads=threads)
        if a.decoders != "nvjpeg2000":
            imgs = ej2k.decode_batch(datas)
            ok = all(im.path == "gpu" and same(im.components, rf.comps)[0] for im, rf in zip(imgs, refs))
            del imgs
            cp.get_default_memory_pool().free_all_blocks()
            t_batch = rounds(lambda: ej2k.decode_batch(datas))
            t_loop = rounds(lambda: [ej2k.decode(x, cpu_below=0) for x in datas])
            t_pool = rounds(lambda: list(pool.map(lambda x: _openjpeg.decode(x, threads=1), datas)))
            t_all = rounds(lambda: [_openjpeg.decode(x, threads=threads) for x in datas])
            r.update(identical=ok, gpu_batch_ips=n / t_batch, gpu_one_call_each_ips=n / t_loop,
                     openjpeg_pool_ips=n / t_pool, openjpeg_all_threads_each_ips=n / t_all)
            cp.get_default_memory_pool().free_all_blocks()
        if nvj is not None:
            for nth in (int(x) for x in a.nvj_threads.split(",") if x):
                workers = [(nvjpeg2k.NvJpeg2k(), cp.cuda.Stream(non_blocking=True)) for _ in range(nth)]
                tpool = cf.ThreadPoolExecutor(nth)

                def run_nvj(workers=workers, tpool=tpool, nth=nth):
                    def part(k):
                        h, st = workers[k]
                        return [h.decode(x, st) for x in datas[k::nth]]
                    return list(tpool.map(part, range(nth)))
                t_par = rounds(run_nvj)
                r[f"nvjpeg2k_{nth}_threads_ips"] = n / t_par
                tpool.shutdown()
                for h, _st in workers:
                    h.close()
            t_nvj = rounds(lambda: [nvj.decode(x) for x in datas])
            cmp_ = [same(nvj.decode(x), rf.comps) for x, rf in zip(datas, refs)]
            r.update(nvjpeg2k_one_call_each_ips=n / t_nvj, nvjpeg2k_identical=sum(c[0] for c in cmp_),
                     nvjpeg2k_max_diff=max((c[1] or 0) for c in cmp_))
        res.append(r)
        nan = float("nan")
        print(f"{r['dir']:22s} {r['mp']:6.3f} MP {r['bpp']:5.2f} bpp identical={r.get('identical')}  "
              f"batch {r.get('gpu_batch_ips', nan):7.1f}/s  "
              f"one call {r.get('gpu_one_call_each_ips', nan):6.1f}/s  OpenJPEG pool {r.get('openjpeg_pool_ips', nan):6.1f}/s  "
              f"OpenJPEG {threads}T each {r.get('openjpeg_all_threads_each_ips', nan):6.1f}/s  "
              f"nvJPEG2000 {r.get('nvjpeg2k_one_call_each_ips', float('nan')):6.1f}/s "
              f"2T {r.get('nvjpeg2k_2_threads_ips', float('nan')):6.1f}/s 4T {r.get('nvjpeg2k_4_threads_ips', float('nan')):6.1f}/s "
              f"({r.get('nvjpeg2k_identical', '-')}/{n} identical)", flush=True)
        json.dump(res, open(a.out, "w"), indent=1)
    json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
