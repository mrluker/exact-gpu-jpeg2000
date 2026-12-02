"""Reproduce the main checks and timings on your own GPU, with nothing but this library and Pillow.

python bench/quick_check.py [--out result.json] [--sizes 0.25,1,4,16] [--runs 5]

Makes synthetic photo-like images (smooth gradients, edges, texture and noise from a fixed seed), encodes them
with Pillow's JPEG 2000 encoder (OpenJPEG inside) lossless (5/3) and lossy (9/7, rate 20), then for each file:
decodes it on the GPU route (cpu_below=0) and with OpenJPEG (the reference) and checks every sample; times the
GPU route against OpenJPEG on 1 thread and on all CPU threads; and notes which route decode() picks by itself
(one small image goes to OpenJPEG on all threads). Then decodes all the files as one batch and checks it too.
Prints the machine, the versions, device_report() and a table. Exits with status 1 if any decode differs.
"""
import argparse
import io
import json
import os
import platform
import statistics
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
import numpy as np                                     # noqa: E402

import exact_gpu_jpeg2000 as ej2k                      # noqa: E402
from exact_gpu_jpeg2000 import _decoder, _openjpeg     # noqa: E402


def synthetic(h, w, seed):
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:h, 0:w].astype(np.float32)
    img = np.empty((h, w, 3), np.float32)
    for c in range(3):
        f1, f2 = rng.uniform(0.002, 0.01, 2)
        base = 0.5 + 0.25 * np.sin(x * f1 + c) * np.cos(y * f2 - c)
        edges = ((x // (w / 7 + c * 3) + y // (h / 5 + c * 2)) % 2) * 0.12
        texture = 0.06 * np.sin(x * 0.3 + y * 0.17 * (c + 1))
        img[..., c] = base + edges + texture + rng.normal(0, 0.03, (h, w))
    return (np.clip(img, 0, 1) * 255).round().astype(np.uint8)


def encode(rgb, lossy):
    from PIL import Image
    buf = io.BytesIO()
    kw = dict(irreversible=True, quality_mode="rates", quality_layers=[20]) if lossy else dict(irreversible=False)
    Image.fromarray(rgb).save(buf, format="JPEG2000", no_jp2=True, **kw)
    return buf.getvalue()


def timed(fn, runs, sync=False):
    import cupy as cp
    fn()
    if sync:
        cp.cuda.Device().synchronize()
    ts = []
    for _ in range(runs):
        t0 = time.perf_counter()
        fn()
        if sync:
            cp.cuda.Device().synchronize()
        ts.append(time.perf_counter() - t0)
    return statistics.median(ts)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="")
    ap.add_argument("--sizes", default="0.25,1,4,16")
    ap.add_argument("--runs", type=int, default=5)
    a = ap.parse_args()
    import PIL
    import cupy as cp
    threads = os.cpu_count() or 1
    rep = ej2k.device_report()
    print(f"machine: {platform.platform()}, {platform.processor()}, {threads} CPU threads")
    print(f"python {platform.python_version()}, cupy {cp.__version__}, Pillow {PIL.__version__}")
    print("device_report:", json.dumps(rep, indent=1, default=str))
    rows, bad, files = [], 0, []
    for mp in [float(s) for s in a.sizes.split(",")]:
        w = int(round((mp * 1e6 * 1.5) ** 0.5))
        h = int(round(w / 1.5))
        rgb = synthetic(h, w, int(mp * 1000))
        for lossy in (False, True):
            data = encode(rgb, lossy)
            ref = _openjpeg.decode(data)
            files.append((data, ref))
            img = ej2k.decode(data, cpu_below=0)
            same = img.path == "gpu" and all(
                np.array_equal(g.get(), r) for g, r in zip(img.components, ref.comps))
            bad += not same
            routed = ej2k.decode(data).path
            t_gpu = timed(lambda: _decoder.decode_gpu(data), a.runs, sync=True) if img.path == "gpu" else float("nan")
            r1 = max(1, a.runs // 2)
            t_1 = timed(lambda: _openjpeg.decode(data, threads=1), r1)
            t_n = timed(lambda: _openjpeg.decode(data, threads=threads), r1)
            row = dict(mp=round(h * w / 1e6, 3), kind="lossy 9/7" if lossy else "lossless 5/3", bytes=len(data),
                       identical=same, path=img.path, reason=img.reason, decode_routes_to=routed,
                       gpu_ms=1e3 * t_gpu,
                       openjpeg_1thread_ms=1e3 * t_1, openjpeg_all_threads_ms=1e3 * t_n)
            rows.append(row)
            print(f"{row['mp']:6.2f} MP {row['kind']:13s} identical={same!s:5s} GPU {row['gpu_ms']:8.1f} ms   "
                  f"OpenJPEG 1 thread {row['openjpeg_1thread_ms']:8.1f} ms   {threads} threads "
                  f"{row['openjpeg_all_threads_ms']:8.1f} ms   decode() picks {routed}", flush=True)
    imgs = ej2k.decode_batch([d for d, _ in files])
    batch_bad = sum(not (im.path == "gpu" and all(np.array_equal(g.get(), r) for g, r in zip(im.components, rf.comps)))
                    for im, (_, rf) in zip(imgs, files))
    print(f"one batch of {len(files)} files: {len(files) - batch_bad} identical")
    bad += batch_bad
    if a.out:
        json.dump(dict(device_report=rep, rows=rows, batch_files=len(files), batch_different=batch_bad),
                  open(a.out, "w"), indent=1, default=str)
    print("all identical" if not bad else f"{bad} DIFFERENT")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
