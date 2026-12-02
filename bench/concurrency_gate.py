"""Concurrency gate: several host threads decode different files at the same time, every result checked against
OpenJPEG's samples.

python bench/concurrency_gate.py --out <json> [--threads 4] [--rounds 3] [--src <package root>] [--measure]
                                 [--streams] [--drop-tables] <file> [<file> ...]

Each round, each of --threads threads walks the file list from a different starting point and decodes every file
four ways: decode() (the route it picks), decode() with the GPU route pinned (cpu_below=0), the GPU path with the
one-code-block-per-warp Tier-1 kernel forced (_decoder.decode_gpu(t1_route="wpb"), whose code-blocks come from a
queue), and decode_batch of three files starting there. Every result must equal OpenJPEG 2.5.4's samples (decoded
once beforehand, single-threaded). --measure sets EJ2K_MEASURE=1 with an empty settings folder, so the library's
background measurement runs while the threads decode. --streams runs each thread inside its own CuPy stream
(non-blocking), as an application with one stream per thread would. --drop-tables runs one more thread that keeps
releasing the layout cache's GPU tables (_decoder.drop_device_tables, what the memory budget does when a decode would
not fit) while the others decode. --src imports the package from another root (default: src/ next to bench/). Exit
status 1 on any difference or unexpected exception.
"""
import argparse
import json
import os
import sys
import tempfile
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--src", default=os.path.join(HERE, "..", "src"))
    ap.add_argument("--measure", action="store_true")
    ap.add_argument("--streams", action="store_true", help="each thread in its own CuPy stream")
    ap.add_argument("--drop-tables", action="store_true", help="a thread keeps dropping the cached GPU tables")
    ap.add_argument("files", nargs="+")
    a = ap.parse_args()
    if a.measure:
        os.environ["EJ2K_MEASURE"] = "1"
        os.environ.pop("EJ2K_NO_MEASURE", None)
        os.environ["EJ2K_SETTINGS_DIR"] = tempfile.mkdtemp(prefix="ej2k_settings_")
    sys.path.insert(0, os.path.abspath(a.src))
    import numpy as np
    import exact_gpu_jpeg2000 as ej2k
    from exact_gpu_jpeg2000 import _decoder

    datas = [open(f, "rb").read() for f in a.files]
    refs = [ej2k.decode_cpu(d, dtype="int32").components for d in datas]

    def same(comps, ref):
        if len(comps) != len(ref):
            return False, "component count"
        for c, r in zip(comps, ref):
            c = c.get() if hasattr(c, "get") else c
            if c.shape != r.shape:
                return False, "shape"
            d = np.abs(c.astype(np.int64) - r.astype(np.int64))
            if d.max() if d.size else 0:
                return False, f"{int((d != 0).sum())} samples differ (max {int(d.max())}); zeros where the reference " \
                              f"is not: {int(((c == 0) & (r != 0)).sum())}"
        return True, ""

    results, lock = [], threading.Lock()

    def record(kind, i, ok, why, path=None):
        with lock:
            results.append(dict(kind=kind, file=os.path.basename(a.files[i]), ok=ok, why=why, path=path))

    def worker(w):
        if a.streams:
            import cupy as cp
            with cp.cuda.Stream(non_blocking=True):
                return work(w)
        return work(w)

    drops = [0]

    def dropper(stop):
        while not stop.is_set():
            _decoder.drop_device_tables()
            drops[0] += 1
            time.sleep(0.0005)

    def work(w):
        n = len(datas)
        for k in range(n):
            i = (k + w * max(1, n // a.threads)) % n
            for kind in ("decode", "decode_gpu_route", "wpb_forced"):
                try:
                    if kind == "decode":
                        img = ej2k.decode(datas[i], dtype="int32")
                        comps, path = img.components, img.path
                    elif kind == "decode_gpu_route":
                        img = ej2k.decode(datas[i], dtype="int32", cpu_below=0)
                        comps, path = img.components, img.path
                    else:
                        try:
                            comps, path = _decoder.decode_gpu(datas[i], t1_route="wpb", dtype="int32").components, "gpu"
                        except (_decoder.Unsupported, _decoder.CodestreamError, _decoder.GpuDeclined) as e:
                            record(kind, i, True, f"declined: {e}", "declined")
                            continue
                    ok, why = same(comps, refs[i])
                    record(kind, i, ok, why, path)
                except Exception as e:                    # noqa: BLE001
                    record(kind, i, False, f"{type(e).__name__}: {e}")
            idx = [(i + j) % n for j in range(min(3, n))]
            try:
                imgs = ej2k.decode_batch([datas[j] for j in idx], dtype="int32")
                for j, img in zip(idx, imgs):
                    ok, why = same(img.components, refs[j])
                    record("decode_batch", j, ok, why, img.path)
            except Exception as e:                        # noqa: BLE001
                record("decode_batch", idx[0], False, f"{type(e).__name__}: {e}")

    t0 = time.time()
    for _ in range(a.rounds):
        stop = threading.Event()
        dt = threading.Thread(target=dropper, args=(stop,)) if a.drop_tables else None
        if dt:
            dt.start()
        ts = [threading.Thread(target=worker, args=(w,)) for w in range(a.threads)]
        for t in ts:
            t.start()
        for t in ts:
            t.join()
        stop.set()
        if dt:
            dt.join()
    bad = [r for r in results if not r["ok"]]
    measuring = [t.name for t in threading.enumerate() if t.name == "ej2k-measure"]
    out = dict(threads=a.threads, rounds=a.rounds, measure=a.measure, streams=a.streams, drop_tables=a.drop_tables,
               table_drops=drops[0], files=len(datas), decodes=len(results),
               failures=len(bad), seconds=round(time.time() - t0, 1), measurement_thread_still_running=bool(measuring),
               by_kind={k: sum(r["kind"] == k for r in results) for k in sorted({r["kind"] for r in results})},
               gpu_decodes=sum(r["path"] == "gpu" for r in results), failed=bad[:50], src=os.path.abspath(a.src))
    json.dump(out, open(a.out, "w"), indent=1)
    print(f"{out['decodes']} decodes ({out['gpu_decodes']} on the GPU) by {a.threads} threads x {a.rounds} rounds: "
          f"{len(bad)} different or failed")
    for r in bad[:10]:
        print("  FAIL", r)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
