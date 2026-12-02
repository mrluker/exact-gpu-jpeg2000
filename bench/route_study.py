"""How well decode() picks its route: every file timed on every route, against the route decode() picks.

python bench/route_study.py --out <json> [--runs 5] [--src <package root>] <file or folder> [...]

Per file: the GPU route (decode with cpu_below=0, synchronised), OpenJPEG on all CPU threads and on one thread
(decode_cpu, NumPy result), and decode() as a user calls it (the route it picks, its own overhead included). Median of
--runs after one warm-up each; the route features (bench and library: _route.features) and the route decode() chose,
with its predicted ratios. Used to tune the routing rule on files that are not in the benchmark (the batch set, the
coding-feature matrix, the tiny images, medical slices), and then to check it on the benchmark.
"""
import argparse
import glob
import json
import os
import statistics
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))


def med(fn, runs):
    fn()
    ts = []
    for _ in range(runs):
        t0 = time.perf_counter()
        fn()
        ts.append(1e3 * (time.perf_counter() - t0))
    return statistics.median(ts)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--runs", type=int, default=5)
    ap.add_argument("--src", default=os.path.join(HERE, "..", "src"))
    ap.add_argument("paths", nargs="+")
    a = ap.parse_args()
    sys.path.insert(0, os.path.abspath(a.src))
    import cupy as cp
    import exact_gpu_jpeg2000 as ej2k
    from exact_gpu_jpeg2000 import _decoder, _route
    files = []
    for p in a.paths:
        files += sorted(glob.glob(os.path.join(p, "**", "*.j2k"), recursive=True)) if os.path.isdir(p) else [p]
    threads = os.cpu_count() or 1
    out = dict(cpu_threads=threads, gpu=cp.cuda.runtime.getDeviceProperties(0)["name"].decode(), files=[])
    for f in files:
        data = open(f, "rb").read()
        rec = dict(file=os.path.relpath(f).replace("\\", "/"), bytes=len(data))
        try:
            prep = _decoder.prepare(data)
            rec["features"] = list(_route.features(prep))
            rec["samples"] = prep.samples
            rec["lossy"] = bool((prep.g.tc["transform"] == 0).any())
            route, th, why = _route.choose(prep)
            rec["chosen"] = "gpu" if route == "gpu" else ("cpu1" if th == 1 else "cpu")
            rec["predicted"] = _route.predict(prep)[0]
            m, _src = _route.models()                  # every ratio, without the rule's limits (to try other rules)
            pts = m["points"]["97" if rec["lossy"] else "53"]
            rec["predicted_all"] = {k: float(__import__("math").exp(_route._near(pts, rec["features"], k)[0]))
                                    for k in ("gpu", "cpu1") if _route._near(pts, rec["features"], k)[0] is not None}
        except (_decoder.Unsupported, _decoder.CodestreamError) as e:
            rec["declined"] = str(e)
            out["files"].append(rec)
            continue

        def gpu():
            ej2k.decode(data, cpu_below=0)
            cp.cuda.Device().synchronize()

        def auto():
            ej2k.decode(data)
            cp.cuda.Device().synchronize()
        rec["ms"] = dict(gpu=med(gpu, a.runs), cpu=med(lambda: ej2k.decode_cpu(data, threads=threads), a.runs),
                         cpu1=med(lambda: ej2k.decode_cpu(data, threads=1), a.runs), decode=med(auto, a.runs))
        rec["prepare_ms"] = med(lambda: _decoder.prepare(data), a.runs)
        best = min(("gpu", "cpu", "cpu1"), key=lambda k: rec["ms"][k])
        rec["best"] = best
        out["files"].append(rec)
        print(f"{rec['file'][-48:]:48s} gpu {rec['ms']['gpu']:8.2f} cpu {rec['ms']['cpu']:8.2f} cpu1 "
              f"{rec['ms']['cpu1']:8.2f} decode {rec['ms']['decode']:8.2f}  chose {rec['chosen']:4s} best {best}",
              flush=True)
    json.dump(out, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
