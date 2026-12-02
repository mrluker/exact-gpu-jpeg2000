"""GPU memory a decode really uses against the library's estimate (gpu_bytes_needed / the batch grouping), per file and
per batch. The peak is read from CuPy's memory pool: emptied (and the layout cache cleared, so the layout's device
tables count) before the decode, its total size after the decode with the result still held is the most the decode
had allocated at once (the pool only grows when it must). "steady" repeats the decode with the layout cached.

python bench/mem_peak.py --out <json> [--files f ...] [--batch name=dir[:chunk] ...]
"""
import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.environ.get("EJ2K_PKG") or os.path.join(HERE, "..", "src"))
os.environ.setdefault("EJ2K_NO_MEASURE", "1")
import cupy as cp                                                     # noqa: E402
from exact_gpu_jpeg2000 import _decoder                               # noqa: E402

pool = cp.get_default_memory_pool()


def fresh():
    with _decoder._layout_lock:
        _decoder._layout_cache.clear()
    import gc
    gc.collect()
    cp.cuda.Device().synchronize()
    pool.free_all_blocks()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--files", nargs="*", default=[])
    ap.add_argument("--batch", nargs="*", default=[])
    a = ap.parse_args()
    res = {"files": [], "batches": []}
    for p in a.files:
        data = open(p, "rb").read()
        fresh()
        prep = _decoder.prepare(data)
        own, ncb = _decoder._bytes_own(prep)
        est = _decoder.gpu_bytes_needed(prep)
        r = dict(file=os.path.basename(p), samples=int(prep.samples), ncb=int(ncb), data=int(prep.tile_len.sum()),
                 estimate_mb=est / 2 ** 20)
        img = None
        try:
            base = pool.total_bytes()
            img = _decoder.decode_gpu(data)
            cp.cuda.Device().synchronize()
            r["peak_first_mb"] = (pool.total_bytes() - base) / 2 ** 20
            r["output_mb"] = sum(c.nbytes for c in img.components) / 2 ** 20
            del img
            cp.cuda.Device().synchronize()
            pool.free_all_blocks()
            base = pool.total_bytes()
            img = _decoder.decode_gpu(data)
            cp.cuda.Device().synchronize()
            r["peak_steady_mb"] = (pool.total_bytes() - base) / 2 ** 20
            del img
        except Exception as e:                          # noqa: BLE001
            r["error"] = f"{type(e).__name__}: {e}"[:160]
        del prep                                        # before the next fresh(), or its blocks are reused unseen
        r["ratio_first"] = r.get("peak_first_mb", 0) / r["estimate_mb"]
        res["files"].append(r)
        print(json.dumps(r), flush=True)
        json.dump(res, open(a.out, "w"), indent=1)
    for spec in a.batch:
        name, rest = spec.split("=", 1)
        d, chunk = rest, ""
        if ":" in rest and rest.rsplit(":", 1)[1].isdigit():
            d, chunk = rest.rsplit(":", 1)
        names = sorted(n for n in os.listdir(d) if n.endswith((".j2k", ".jp2")))
        datas = [open(os.path.join(d, n), "rb").read() for n in names]
        chunk = int(chunk) if chunk else len(datas)
        for k in range(0, len(datas), chunk):
            part = datas[k:k + chunk]
            fresh()
            preps = [_decoder.prepare(x) for x in part]
            owns = [_decoder._bytes_own(p_) for p_ in preps]
            est_all = _decoder._bytes_shared(sum(o for o, _ in owns), sum(n for _, n in owns))
            base = pool.total_bytes()
            outs = _decoder.decode_gpu_batch(part)
            cp.cuda.Device().synchronize()
            peak = (pool.total_bytes() - base) / 2 ** 20
            r = dict(batch=name, first=k, files=len(part), estimate_all_mb=est_all / 2 ** 20, peak_mb=peak,
                     declined=sum(isinstance(o, Exception) for o in outs),
                     output_mb=sum(c.nbytes for o in outs if not isinstance(o, Exception) for c in o.components) / 2 ** 20)
            del outs, preps
            res["batches"].append(r)
            print(json.dumps(r), flush=True)
            json.dump(res, open(a.out, "w"), indent=1)
            if k >= 2 * chunk:                             # three chunks are enough to see the pattern
                break


if __name__ == "__main__":
    main()
