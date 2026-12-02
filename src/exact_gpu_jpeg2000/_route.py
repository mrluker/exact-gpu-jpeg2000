"""Self-configuration: for one image, is the GPU or OpenJPEG on the CPU faster?

One GPU decode has a fixed cost (header parsing, about ten kernel launches, a host round trip) and a Tier-1 latency:
each code-block is decoded serially by one GPU thread, so an image with few, deep code-blocks (high bit depth, few
samples) waits on its slowest blocks. OpenJPEG on the CPU pays per compressed byte and per sample instead, and for
the smallest images one thread beats all of them (thread start-up dominates). No single size threshold captures
this (nor a linear model: the GPU's time steps between its two Tier-1 kernels and has a latency floor), so decode()
compares the routes from measured examples. Three things known after the header is read place an image:

- the compressed size (MB), the decoded samples (millions), the compressed size per code-block (KB) and the
  number of tiles (OpenJPEG's thread scaling depends on it);

and the time ratios of the routes (the GPU, OpenJPEG on all CPU threads, OpenJPEG on one thread) are taken from the
three nearest measured images in log(MB, samples, KB per code-block, tiles), weighted by inverse distance,
separately for the reversible 5/3 and the irreversible 9/7 (an image larger than every measured one gets at most the GPU/CPU
ratio of the largest ones: the GPU's lead grows with size). decode() takes the route predicted fastest
(GPU_MARGIN); the samples are the same on every route. The examples are measured per machine (GPU, driver and CPU thread
count) only when asked: by configure(), or once in the background on first use when EJ2K_MEASURE=1 is set. Nothing
is measured otherwise; no thread is started. The measurement: synthetic images (smooth and noisy RGB, smooth and noisy 16-bit gray; 300 samples to
4 MP; some tiled; lossy at two rates) encoded by Pillow's JPEG 2000 encoder (OpenJPEG inside) and decoded on each route. They are kept in a
settings file. Before a measurement exists, the examples measured on the development machine are used.

Pins: EJ2K_CPU_BELOW=<samples> or decode(cpu_below=<samples>) replaces the models with one threshold for both paths
(below it: OpenJPEG on all CPU threads); 0 always uses the GPU. Batches always use the GPU.
"""
from __future__ import annotations

import json
import math
import os
import statistics
import threading
import time

import numpy as np

from . import _env

VERSION = 15         # 15: tiny and small examples (OpenJPEG's thread start-up dominates there), the fastest predicted route
#                     (no GPU margin), more runs for fast decodes: examples measured again
K_NEAREST = 3
GPU_MARGIN = 1.0           # the GPU when predicted faster than the CPU (0.85, the GPU only when predicted at least 15%
#                            faster, misrouted more files outside the benchmark: bench/route_study.py, 2026-12-01)
FEATURES = ("1", "MB", "Msamples", "KB per code-block", "tiles")      # (the first entry is unused since version 3)
# the examples measured by configure() on the development machine (a GTX 1070 + i7-6700, 8 threads, 2026-11-29),
# used until this machine has its own
try:
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "_route_defaults.json")) as _f:
        DEFAULTS = json.load(_f)
except (OSError, ValueError):
    DEFAULTS = None

_state = {"settings": None, "source": "defaults", "measuring": False, "loaded": False}
_lock = threading.Lock()


def _settings_path():
    base = os.environ.get("EJ2K_SETTINGS_DIR") or os.path.join(
        os.environ.get("LOCALAPPDATA") or os.path.join(os.path.expanduser("~"), ".cache"), "exact_gpu_jpeg2000")
    return os.path.join(base, "settings.json")


def _machine_key():
    from . import _no_cuda_device
    no_gpu = _no_cuda_device()
    if no_gpu:                                  # never start CUDA without a device (see _no_cuda_device)
        raise RuntimeError(no_gpu)
    import cupy as cp
    dev = cp.cuda.Device()
    props = cp.cuda.runtime.getDeviceProperties(dev.id)
    return f"{props['name'].decode()}|driver {cp.cuda.runtime.driverGetVersion()}|{os.cpu_count()} cpu threads"


def features(prep):
    """(MB, Msamples, KB per code-block, tiles) of a prepared decode."""
    mb = float(prep.tile_len.sum()) / 1e6
    ncb = max(1, len(prep.g.cb["tc"]))
    return mb, prep.samples / 1e6, 1e3 * mb / ncb, float(len(prep.tile_len))


def _logf(f):
    return np.log(np.maximum(np.asarray(f, dtype=float), 1e-6))


def pinned():
    """(threshold, source) when EJ2K_CPU_BELOW pins the route, else None."""
    env = os.environ.get("EJ2K_CPU_BELOW")
    if env is None or env.strip() == "":
        return None
    v = _env.num("EJ2K_CPU_BELOW", None, float, 0.0)    # (a value that is not a finite number >= 0: one warning)
    return None if v is None else (int(v), "EJ2K_CPU_BELOW")


def _valid(s):
    try:
        if s.get("version") != VERSION:
            return False
        c1 = s.get("cpu1_max_samples", 1_000_000)
        if not (isinstance(c1, (int, float)) and math.isfinite(c1) and c1 >= 0):
            return False
        for kind in ("53", "97"):
            pts = s["points"][kind]
            if len(pts) < K_NEAREST:
                return False
            for p in pts:
                if not all(isinstance(p[k], (int, float)) and math.isfinite(p[k]) and p[k] > 0
                           for k in ("mb", "msamples", "kb_per_cb", "tiles", "gpu", "cpu")):
                    return False
                if "cpu1" in p and not (isinstance(p["cpu1"], (int, float)) and math.isfinite(p["cpu1"])
                                        and p["cpu1"] > 0):
                    return False
        return True
    except (AttributeError, KeyError, TypeError):
        return False


def _load():
    """The stored models for this machine, if any and well formed (a damaged or older entry is ignored)."""
    _state["loaded"] = True
    try:
        with open(_settings_path()) as f:
            allm = json.load(f)
        s = allm.get(_machine_key()) if isinstance(allm, dict) else None
        if _valid(s):
            _state["settings"] = s
            _state["source"] = f"measured {s.get('measured_at', '?')} (settings file)"
    except Exception:                       # noqa: BLE001  (no file, damaged JSON, no GPU: defaults)
        pass


def models():
    """(examples, source) in use: the measured ones, or the development machine's, or None."""
    with _lock:
        if _state["settings"] is None and not _state["loaded"]:
            _load()
        if _state["settings"] is not None:
            return _state["settings"], _state["source"]
    if DEFAULTS is not None and _valid(DEFAULTS):
        return DEFAULTS, "defaults (measured on the development machine)"
    return None, "none"


_tables = {}          # (id of an example list, key) -> (the list, log features, their scale, log ratios): built once


def _table(pts, key):
    t = _tables.get((id(pts), key))
    if t is None or t[0] is not pts:
        cand = [p for p in pts if key in p]
        if not cand:
            t = (pts, None, None, None)
        else:
            X = np.array([_logf((p["mb"], p["msamples"], p["kb_per_cb"], p["tiles"])) for p in cand])
            scale = X.std(axis=0) + 1e-9
            t = (pts, X, scale, np.array([np.log(p[key] / p["cpu"]) for p in cand]))
        if len(_tables) > 64:
            _tables.clear()
        _tables[(id(pts), key)] = t
    return t


def _near(pts, f, key):
    """Inverse-distance-weighted mean of log(time[key] / time["cpu"]) over the K nearest examples that have key."""
    _pts, X, scale, logr = _table(pts, key)
    if X is None:
        return None, None
    d = np.sqrt((((X - _logf(f)) / scale) ** 2).sum(axis=1))
    idx = np.argsort(d)[:K_NEAREST]
    w = 1.0 / (d[idx] + 1e-3)
    r = logr[idx]
    return float((w * r).sum() / w.sum()), float(d[idx].min())


def predict(prep):
    """Predicted time of each route relative to OpenJPEG on all CPU threads (1.0), and the source:
    ({"gpu": .., "cpu": 1.0, "cpu1": ..}, src). cpu1 only for images no larger than the measured ones."""
    s, src = models()
    if not s:
        return None, src
    kind = "97" if bool((prep.g.tc["transform"] == 0).any()) else "53"
    pts = s["points"][kind]
    f = features(prep)
    est = {"cpu": 1.0}
    rg, _ = _near(pts, f, "gpu")
    est["gpu"] = float(np.exp(rg))
    max_ms = max(p["msamples"] for p in pts)
    if f[1] > max_ms:                     # larger than every measured image: the GPU's lead only grows with size
        est["gpu"] = min(est["gpu"], min(p["gpu"] / p["cpu"] for p in pts if p["msamples"] >= 0.99 * max_ms))
    if prep.samples <= s.get("cpu1_max_samples", 1_000_000):
        r1, _ = _near(pts, f, "cpu1")
        if r1 is not None:
            est["cpu1"] = float(np.exp(r1))
    return est, src


def choose(prep):
    """("gpu" | "cpu", CPU threads, reason) for one image."""
    threads = os.cpu_count() or 1
    est, src = predict(prep)
    if est is None:                                    # no model: the GPU, as with cpu_below=0
        return "gpu", threads, "no routing model"
    cpu_best = min((k for k in est if k != "gpu"), key=est.get)
    best = "gpu" if est["gpu"] <= GPU_MARGIN * est[cpu_best] else cpu_best
    txt = ", ".join(f"{k} {v:.2f}" for k, v in est.items()) + " (times relative to OpenJPEG on all threads)"
    if best == "gpu":
        return "gpu", threads, f"predicted {txt} ({src})"
    return "cpu", (1 if best == "cpu1" else threads), (
        f"predicted faster on OpenJPEG with {1 if best == 'cpu1' else threads} CPU thread"
        f"{'' if best == 'cpu1' else 's'}: {txt} ({src})")


# ---------------------------------------------------------------- measurement

def _images():
    """The synthetic measurement images: (name, array, tile size or None, code-block size or None) with smooth and
    noisy RGB and 16-bit gray, some tiled, two with 4x4 code-blocks (OpenJPEG's thread pool handles those badly:
    a Sentinel-2 60 m band with 4x4 code-blocks takes longer on eight threads than on one)."""
    rng = np.random.default_rng(7)
    out = []
    for kind, mp, noise, tile, cblk in (
            ("rgb", 0.0003, 0.12, None, None), ("rgb", 0.004, 0.12, None, None), ("rgb", 0.016, 0.12, None, None),
            ("gray16", 0.001, 0.12, None, None), ("gray16", 0.016, 0.12, None, None),
            ("rgb", 0.0625, 0.02, None, None), ("rgb", 0.25, 0.02, None, None), ("rgb", 1.0, 0.02, None, None),
            ("rgb", 4.0, 0.02, None, None),
            ("rgb", 0.0625, 0.12, None, None), ("rgb", 0.25, 0.12, None, None), ("rgb", 1.0, 0.12, None, None),
            ("rgb", 3.0, 0.12, None, None),
            ("gray16", 0.0625, 0.12, None, None), ("gray16", 0.25, 0.12, None, None), ("gray16", 1.0, 0.12, None, None),
            ("gray16", 2.0, 0.12, None, None), ("gray16", 4.0, 0.12, None, None),
            ("gray16", 1.0, 0.03, None, None), ("gray16", 4.0, 0.03, None, None),
            ("rgb", 1.0, 0.12, 256, None), ("gray16", 1.0, 0.12, 256, None), ("gray16", 4.0, 0.12, 512, None),
            ("gray16", 1.0, 0.12, 256, 4), ("gray16", 3.0, 0.12, 192, 4)):
        w = int(round((mp * 1e6 * 1.5) ** 0.5))
        h = int(round(w / 1.5))
        y, x = np.mgrid[0:h, 0:w].astype(np.float32)
        nc = 3 if kind == "rgb" else 1
        img = np.stack([0.5 + 0.3 * np.sin(x * (0.003 + 0.002 * c)) * np.cos(y * 0.004) for c in range(nc)], 2)
        img = np.clip(img + rng.normal(0, noise, img.shape), 0, 1)
        tag = f"{kind} {mp:g} MP noise {noise}" + (f" tiles {tile}" if tile else "") + (f" cblk {cblk}" if cblk else "")
        if kind == "rgb":
            out.append((tag, (img * 255).astype(np.uint8), tile, cblk))
        else:
            out.append((tag, (img[..., 0] * 65535).astype(np.uint16), tile, cblk))
    return out


def _encode(a, lossy, rate=20, tile=None, cblk=None):
    import io

    from PIL import Image
    im = Image.fromarray(a) if a.dtype == np.uint8 else Image.frombytes("I;16", (a.shape[1], a.shape[0]),
                                                                          a.astype("<u2").tobytes())
    kw = dict(irreversible=True, quality_mode="rates", quality_layers=[rate]) if lossy else dict(irreversible=False)
    if tile:
        kw["tile_size"] = (tile, tile)
    if cblk:
        kw["codeblock_size"] = (cblk, cblk)
    buf = io.BytesIO()
    im.save(buf, format="JPEG2000", no_jp2=True, **kw)
    return buf.getvalue()


def _time(fn, runs):
    fn()
    ts = []
    for _ in range(runs):
        t0 = time.perf_counter()
        fn()
        ts.append(time.perf_counter() - t0)
    return 1e3 * statistics.median(ts)


def measure(save=True) -> dict:
    """Time the GPU route and OpenJPEG on all CPU threads and on one thread on synthetic images and keep the
    examples for this machine. About a minute."""
    import cupy as cp

    from . import _cpu_route, _decoder, decode
    threads = os.cpu_count() or 1
    cpu1_max = 1_000_000                       # one CPU thread is timed (and later considered) up to 1 M samples
    res = {"version": VERSION, "features": list(FEATURES[1:]), "points": {}, "cpu1_max_samples": cpu1_max}
    imgs = _images()
    for kind, lossy in (("53", False), ("97", True)):
        pts = []
        for (name, a, tile, cblk), rate in [(im, None) for im in imgs] if not lossy else \
                [(im, r_) for im in imgs for r_ in (40, 8)]:
            data = _encode(a, lossy, rate or 20, tile, cblk)
            if rate:
                name = f"{name} rate {rate}"
            f = features(_decoder.prepare(data))
            runs = 9 if a.size <= 100_000 else 3 if a.size <= 4_000_000 else 2

            def gpu():
                decode(data, cpu_below=0)
                cp.cuda.Device().synchronize()

            def cpu(n):
                _cpu_route(data, "measure", n)
                cp.cuda.Device().synchronize()
            p = dict(name=name, mb=f[0], msamples=f[1], kb_per_cb=f[2], tiles=f[3], gpu=_time(gpu, runs),
                     cpu=_time(lambda: cpu(threads), runs))
            if a.size <= cpu1_max:
                p["cpu1"] = _time(lambda: cpu(1), runs)
            pts.append(p)
        res["points"][kind] = [{k: (round(v, 6) if isinstance(v, float) else v) for k, v in p.items()} for p in pts]
    res["measured_at"] = time.strftime("%Y-%m-%d %H:%M")
    res["cpu_threads"] = threads
    with _lock:
        _state["settings"] = res
        _state["source"] = f"measured {res['measured_at']}"
        _state["loaded"] = True
    if save:
        try:
            p = _settings_path()
            os.makedirs(os.path.dirname(p), exist_ok=True)
            allm = {}
            try:
                with open(p) as f:
                    allm = json.load(f)
            except (OSError, ValueError):
                pass
            if not isinstance(allm, dict):
                allm = {}                          # a damaged file is replaced
            allm[_machine_key()] = res
            tmp = f"{p}.{os.getpid()}.tmp"           # written whole, then moved into place
            with open(tmp, "w") as f:
                json.dump(allm, f, indent=1)
            os.replace(tmp, p)
        except Exception:                          # noqa: BLE001  (keep the result for this process only)
            pass
    return res


def measure_in_background():
    """With EJ2K_MEASURE=1 only: start the measurement once per process, if it was never made on this machine and
    Pillow is present. Its timings overlap the caller's decodes, so configure() (in the foreground) is better."""
    with _lock:
        if (_state["measuring"] or _state["settings"] is not None or os.environ.get("EJ2K_MEASURE") != "1"
                or os.environ.get("EJ2K_NO_MEASURE")):
            return
        if not _state["loaded"]:
            _load()
        if _state["settings"] is not None:
            return
        _state["measuring"] = True
    try:
        import PIL  # noqa: F401
    except ImportError:
        return

    def run():
        try:
            measure()
        except Exception:                   # noqa: BLE001  (keep the defaults)
            pass
    threading.Thread(target=run, name="ej2k-measure", daemon=True).start()
